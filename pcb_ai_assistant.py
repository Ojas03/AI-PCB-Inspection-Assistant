import os
import re
import ollama
import chromadb

# ------------------------------------
# Configuration
# ------------------------------------

MODEL = "gemma3:4b"

IMAGE = "images/pcb1.png"

DB_PATH = "chroma_db"

COLLECTION = "pcb_manuals"

REPORT_FOLDER = "reports"

# ------------------------------------
# Check image
# ------------------------------------

if not os.path.exists(IMAGE):
    print("Image not found.")
    exit()

os.makedirs(REPORT_FOLDER, exist_ok=True)

# ------------------------------------
# Step 1
# Vision Inspection
# ------------------------------------

print("="*70)
print("STEP 1 : PCB IMAGE INSPECTION")
print("="*70)

vision_prompt = """
You are an IPC Certified PCB Inspector.

Analyze this PCB image carefully.

Return ONLY this format.

PCB Status:
PASS or FAIL

Detected Defect:

Location:

Cause:

Severity:

Recommendation:
"""

vision = ollama.chat(
    model=MODEL,
    messages=[
        {
            "role":"user",
            "content":vision_prompt,
            "images":[IMAGE]
        }
    ]
)

vision_result = vision["message"]["content"]

print(vision_result)

# ------------------------------------
# Step 2
# Extract Defect
# ------------------------------------

match = re.search(
    r"Detected Defect:\s*(.*)",
    vision_result,
    re.IGNORECASE
)

if match:
    defect = match.group(1).strip()
else:
    defect = "PCB defect"

print("\nDetected Defect :", defect)

# ------------------------------------
# Step 3
# Search RAG
# ------------------------------------

client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_collection(COLLECTION)

embedding = ollama.embed(
    model="nomic-embed-text",
    input=defect
)["embeddings"][0]

results = collection.query(
    query_embeddings=[embedding],
    n_results=3
)

context = "\n\n".join(results["documents"][0])

# ------------------------------------
# Step 4
# Generate Repair Guide
# ------------------------------------

repair_prompt = f"""
You are an Electronics Repair Engineer.

Use ONLY the provided context.

Context

{context}

Question

{defect}

Return

Definition

Cause

Repair Procedure

Inspection Method

Prevention

Reference
"""

repair = ollama.chat(
    model=MODEL,
    messages=[
        {
            "role":"user",
            "content":repair_prompt
        }
    ]
)

repair_result = repair["message"]["content"]

print("\n")
print("="*70)
print("STEP 2 : REPAIR GUIDE")
print("="*70)

print(repair_result)

# ------------------------------------
# Step 5
# Save Report
# ------------------------------------

report = f"""
==================================================

PCB INSPECTION REPORT

==================================================

Image

{IMAGE}

--------------------------------------------------

VISION RESULT

--------------------------------------------------

{vision_result}

--------------------------------------------------

REPAIR GUIDE

--------------------------------------------------

{repair_result}

==================================================
"""

report_path = os.path.join(
    REPORT_FOLDER,
    "pcb_report.txt"
)

with open(report_path,"w",encoding="utf-8") as f:
    f.write(report)

print("\n")
print("="*70)
print("Report Saved")
print(report_path)
print("="*70)