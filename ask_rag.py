import chromadb
import ollama

DB_PATH = "chroma_db"
COLLECTION = "pcb_manuals"

client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection(COLLECTION)

query = input("Enter PCB Defect : ")

# Create embedding
embedding = ollama.embed(
    model="nomic-embed-text",
    input=query
)["embeddings"][0]

results = collection.query(
    query_embeddings=[embedding],
    n_results=3
)

context = "\n\n".join(results["documents"][0])

prompt = f"""
You are an IPC Certified PCB Quality Engineer.

Answer ONLY using the provided context.

Context:

{context}

Question:

{query}

Provide your answer in the following format.

Definition

Cause

Repair Procedure

Inspection Method

Prevention

Reference
"""

response = ollama.chat(
    model="gemma3:4b",
    messages=[
        {
            "role":"user",
            "content":prompt
        }
    ]
)

print("\n")
print("="*70)
print("PCB REPAIR GUIDE")
print("="*70)
print(response["message"]["content"])