import os
import sys
import subprocess
import tempfile
import threading
import queue
import chromadb
from sentence_transformers import SentenceTransformer
from faster_whisper import WhisperModel
import ollama

# ── Config ────────────────────────────────────────────────
MODEL        = "qwen2.5:0.5b"
DB_PATH      = "/home/gk22888pi/college_db"
PIPER_MODEL  = "/home/gk22888pi/piper-voices/en_GB-cori-medium.onnx"
RESPONSE_WAV = "/home/gk22888pi/response.wav"
TOP_K        = 5
RECORD_SECS  = 6
# ──────────────────────────────────────────────────────────

print("Loading STT model...")
stt = WhisperModel("tiny", device="cpu", compute_type="int8")

print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

print("Connecting to vector DB...")
client     = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection("lbsce")

print(f"\nLBSCE Voice Assistant ready!")
print(f"DB has {collection.count()} chunks.")
print("Press Enter to speak, or type your question directly.\n")

# ── RAG retrieval ─────────────────────────────────────────
def retrieve(question):
    vec     = embedder.encode([question]).tolist()
    results = collection.query(query_embeddings=vec, n_results=TOP_K)
    chunks  = [c[:500] for c in results["documents"][0]]
    sources = [m["url"] for m in results["metadatas"][0]]
    return chunks, sources

# ── LLM with streaming ────────────────────────────────────
def stream_llm(question, chunks):
    context = "\n\n".join(chunks)
    prompt  = f"""You are a helpful voice assistant for LBS College of Engineering, Kasaragod, Kerala.
Use the context below to answer accurately and naturally.
- If listing people or items, list ALL of them found in the context.
- Answer in clear, natural sentences.
- If the answer is not in the context, say: I could not find that information on the college website.
- Never invent or guess information.

Context:
{context}

Question: {question}
Answer:"""

    stream = ollama.chat(
        model    = MODEL,
        messages = [{"role": "user", "content": prompt}],
        stream   = True
    )

    sentence   = ""
    full_reply = ""

    for chunk in stream:
        token = chunk["message"]["content"]
        sys.stdout.write(token)
        sys.stdout.flush()
        sentence   += token
        full_reply += token

        # speak sentence by sentence
        if any(sentence.rstrip().endswith(p) for p in [".", "!", "?", "\n"]):
            s = sentence.strip()
            if s:
                speak(s)
            sentence = ""

    # speak any leftover
    if sentence.strip():
        speak(sentence.strip())

    print()
    return full_reply

# ── TTS ───────────────────────────────────────────────────
def speak(text):
    text = text.replace('"', '').replace("'", "").strip()
    if not text:
        return
    cmd = f'echo "{text}" | python3 -m piper --model {PIPER_MODEL} --output_file {RESPONSE_WAV} 2>/dev/null'
    subprocess.run(cmd, shell=True)
    # play if aplay available (needs USB speaker)
    if subprocess.run(["which", "aplay"], capture_output=True).returncode == 0:
        subprocess.run(["aplay", "-q", RESPONSE_WAV])
    else:
        print(f"  [Audio saved: {RESPONSE_WAV}]")

# ── STT ───────────────────────────────────────────────────
def record_and_transcribe():
    path = tempfile.mktemp(suffix=".wav")
    print(f"Recording for {RECORD_SECS} seconds... speak now!")
    result = subprocess.run(
        ["arecord", "-d", str(RECORD_SECS), "-f", "cd", "-t", "wav", path],
        capture_output=True
    )
    if result.returncode != 0:
        print("No microphone detected — type your question instead.")
        return None
    print("Transcribing...")
    segments, _ = stt.transcribe(path, beam_size=1)
    text = " ".join([s.text for s in segments]).strip()
    os.remove(path)
    return text

# ── Main loop ─────────────────────────────────────────────
while True:
    print("─" * 50)
    user_input = input("Press Enter to speak | Type question | 'quit' to exit\n> ").strip()

    if user_input.lower() == "quit":
        print("Goodbye!")
        break

    if user_input == "":
        question = record_and_transcribe()
        if not question:
            continue
        print(f"You said: {question}")
    else:
        question = user_input

    if not question:
        continue

    print(f"\nSearching knowledge base...")
    chunks, sources = retrieve(question)

    print(f"Generating answer...\n")
    reply = stream_llm(question, chunks)

    print(f"\nSources:")
    for s in set(sources):
        print(f"  {s}")
