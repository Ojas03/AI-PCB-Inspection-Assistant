import ollama
import os

MODEL = "gemma3:4b"
IMAGE = "images/pcb1.png"

if not os.path.exists(IMAGE):
    print(f"Image not found: {IMAGE}")
    exit()

prompt = """
You are an IPC Certified PCB Quality Inspector.

Analyze this PCB image.

Return:

1. PCB Status (PASS/FAIL)
2. Components Detected
3. Defects Detected
4. Defect Location
5. Possible Cause
6. Severity
7. Recommendation
8. Confidence

If you are uncertain, clearly mention that manual inspection is recommended.
"""

response = ollama.chat(
    model=MODEL,
    messages=[
        {
            "role": "user",
            "content": prompt,
            "images": [IMAGE],
        }
    ],
)

print("\n========== PCB Inspection ==========\n")
print(response["message"]["content"])