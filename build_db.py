import json
import chromadb
from sentence_transformers import SentenceTransformer
import os

print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

print("Loading scraped data...")
with open("/home/gk22888pi/college_data.json") as f:
    data = json.load(f)

print("Setting up ChromaDB...")
client = chromadb.PersistentClient(path="/home/gk22888pi/college_db")
collection = client.get_or_create_collection(
    name="lbsce",
    metadata={"hnsw:space": "cosine"}
)

def chunk_text(text, chunk_size=400, overlap=50):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

print("Chunking and embedding pages...")
all_chunks = []
all_ids = []
all_metas = []

chunk_id = 0
for page in data:
    chunks = chunk_text(page["text"])
    for chunk in chunks:
        if len(chunk.strip()) > 50:
            all_chunks.append(chunk)
            all_ids.append(f"chunk_{chunk_id}")
            all_metas.append({"url": page["url"]})
            chunk_id += 1

print(f"Total chunks created: {len(all_chunks)}")

BATCH_SIZE = 50
for i in range(0, len(all_chunks), BATCH_SIZE):
    batch_chunks = all_chunks[i:i+BATCH_SIZE]
    batch_ids = all_ids[i:i+BATCH_SIZE]
    batch_metas = all_metas[i:i+BATCH_SIZE]

    embeddings = embedder.encode(batch_chunks).tolist()

    collection.add(
        documents=batch_chunks,
        embeddings=embeddings,
        ids=batch_ids,
        metadatas=batch_metas
    )
    print(f"  Indexed {min(i+BATCH_SIZE, len(all_chunks))}/{len(all_chunks)} chunks...")

print(f"\nDone! Vector DB saved to ~/college_db")
print(f"Total chunks indexed: {collection.count()}")
