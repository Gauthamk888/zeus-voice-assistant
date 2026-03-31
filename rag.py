import chromadb
from sentence_transformers import SentenceTransformer
import ollama

MODEL = "qwen2.5:0.5b"
DB_PATH = "/home/gk22888pi/college_db"
TOP_K = 3

print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

print("Connecting to vector DB...")
client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection("lbsce")

print(f"DB has {collection.count()} chunks ready.")
print("\nLBSCE College Assistant ready! Type your question or 'quit' to exit.\n")

def ask(question):
    query_vec = embedder.encode([question]).tolist()

    results = collection.query(
        query_embeddings=query_vec,
        n_results=TOP_K
    )

    chunks = results["documents"][0]
    sources = [m["url"] for m in results["metadatas"][0]]

    chunks_trimmed = [c[:300] for c in chunks]
    context = "\n\n".join(chunks_trimmed)

    prompt = f"""You are a helpful assistant for LBS College of Engineering (LBSCE), Kasaragod, Kerala.
Answer the question using ONLY the context provided below.
If the answer is not in the context, say "I could not find that information on the college website."
Do not make up any information.

Context:
{context}

Question: {question}

Answer:"""

    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    answer = response["message"]["content"]

    print(f"\nAnswer: {answer}")
    print(f"\nSources:")
    for s in set(sources):
        print(f"  - {s}")
    print()

while True:
    question = input("You: ").strip()
    if question.lower() == "quit":
        break
    if question:
        ask(question)
