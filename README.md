# Zeus — Offline Voice AI Assistant

A fully offline personal assistant robot running on Raspberry Pi 5.

## Features
- Wake word detection ("Zeus" / "Hey Zeus")
- Speech to text using faster-whisper (Whisper base)
- LLM inference via Ollama (Qwen2.5)
- Text to speech using Piper TTS with Optimus Prime style voice effects
- RAG pipeline for institutional website Q&A using ChromaDB
- SG90 servo motor control via lgpio
- Bluetooth speaker support via PipeWire
- 100% offline — zero cloud dependency

## Hardware
- Raspberry Pi 5 (8GB)
- USB microphone
- Bluetooth speaker (JBL Mini Boost 4)
- SG90 servo motor
- USB audio adapter

## Installation

### 1. Install dependencies
pip install faster-whisper ollama chromadb sentence-transformers piper-tts openwakeword lgpio

### 2. Install system packages
sudo apt install sox portaudio19-dev -y

### 3. Download Piper voice
cd ~/piper-voices
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/ryan/high/en_US-ryan-high.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/ryan/high/en_US-ryan-high.onnx.json

### 4. Pull Ollama model
ollama pull qwen2.5:0.5b

### 5. Run
python3 assistant.py

## RAG Setup
python3 scraper_wp.py   # scrape website
python3 build_db.py     # build vector DB
python3 rag.py          # test RAG queries

## Voice Commands
- Say "Zeus" or "Hey Zeus" to activate
- "move hand 90" — rotate servo to 90 degrees
- "volume 50" — set volume
- "clear" — reset conversation memory
- "sleep" — return to wake word mode
- "quit" — exit

## Project Structure
assistant.py     — main voice assistant with wake word + servo
rag.py           — RAG query interface
scraper_wp.py    — WordPress API scraper
build_db.py      — vector database builder
requirements.txt — Python dependencies
