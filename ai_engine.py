import os
import re
import ollama
import chromadb

MODEL = "gemma3:4b"
DB_PATH = "chroma_db"
COLLECTION = "pcb_manuals"


def inspect_pcb(image_path):

    vision_prompt = """
You are an IPC Certified PCB Inspector.

Analyze this PCB image conservatively.

Rules:
1. Do NOT invent defects.
2. Report only visible defects.
3. If image quality is insufficient, say "Manual inspection required."

Return exactly:

PCB Status:
Detected Defect:
Location:
Possible Cause:
Severity:
Recommendation:
Confidence:
"""

    vision = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": vision_prompt,
                "images": [image_path]
            }
        ]
    )

    vision_result = vision["message"]["content"]

    match = re.search(
        r"Detected Defect:\s*(.*)",
        vision_result,
        re.IGNORECASE
    )

    defect = match.group(1).strip() if match else "PCB defect"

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

    repair_prompt = f"""
Use ONLY the provided context.

Context:
{context}

Question:
{defect}

Return:

Definition

Cause

Repair Procedure

Inspection Method

Prevention
"""

    repair = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": repair_prompt
            }
        ]
    )

    repair_result = repair["message"]["content"]

    return {
        "vision": vision_result,
        "repair": repair_result
    }