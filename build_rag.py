import os
import fitz
import chromadb
import ollama

# -----------------------------
# Configuration
# -----------------------------
PDF_FOLDER = "docs"
DB_PATH = "chroma_db"
COLLECTION_NAME = "pcb_manuals"

CHUNK_SIZE = 1000
OVERLAP = 200

# -----------------------------
# Create ChromaDB
# -----------------------------
client = chromadb.PersistentClient(path=DB_PATH)

try:
    client.delete_collection(COLLECTION_NAME)
except:
    pass

collection = client.get_or_create_collection(COLLECTION_NAME)


def chunk_text(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


print("=" * 60)
print("Building Knowledge Base...")
print("=" * 60)

for pdf in os.listdir(PDF_FOLDER):

    if not pdf.endswith(".pdf"):
        continue

    print(f"\nReading {pdf}")

    doc = fitz.open(os.path.join(PDF_FOLDER, pdf))

    text = ""

    for page in doc:
        text += page.get_text()

    chunks = chunk_text(text, CHUNK_SIZE, OVERLAP)

    print(f"Total Chunks : {len(chunks)}")

    for index, chunk in enumerate(chunks):

        embedding = ollama.embed(
            model="nomic-embed-text",
            input=chunk
        )["embeddings"][0]

        collection.add(
            ids=[f"{pdf}_{index}"],
            documents=[chunk],
            embeddings=[embedding],
            metadatas=[{
                "source": pdf,
                "chunk": index
            }]
        )

print("\nKnowledge Base Created Successfully!")