import os
import sys
import subprocess
import tempfile
import re
import time
import ollama
from faster_whisper import WhisperModel

# ── Config ─────────────────────────────────────────────────────
MODEL        = "qwen2.5:0.5b"
PIPER_MODEL  = "/home/gk22888pi/piper-voices/en_US-ryan-high.onnx"
RAW_WAV      = "/home/gk22888pi/raw.wav"
RESPONSE_WAV = "/home/gk22888pi/response.wav"
SINK         = "bluez_output.41_42_45_CA_19_08.1"
RECORD_SECS  = 4
SERVO_PIN    = 18
MIC_DEVICE   = "plughw:2,0"
VOLUME       = 0.3
# ───────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a friendly AI assistant running on a Raspberry Pi 5.
Keep all responses under 2 sentences unless asked for more detail.
Be conversational, helpful and concise."""

conversation = [{"role": "system", "content": SYSTEM_PROMPT}]

# ── Servo setup ────────────────────────────────────────────────
try:
    import lgpio
    _h = lgpio.gpiochip_open(0)
    lgpio.gpio_claim_output(_h, SERVO_PIN)
    _servo_available = True
    print("Servo ready on GPIO 18")

    def move_servo(degrees):
        degrees = max(0, min(180, int(degrees)))
        pulse   = 500 + (degrees / 180.0) * 2000
        for _ in range(40):
            lgpio.gpio_write(_h, SERVO_PIN, 1)
            time.sleep(pulse / 1_000_000)
            lgpio.gpio_write(_h, SERVO_PIN, 0)
            time.sleep(0.02 - pulse / 1_000_000)
        print(f"Servo → {degrees}°")
        return True

except Exception as e:
    _servo_available = False
    print(f"Servo not available: {e}")

    def move_servo(degrees):
        print("Servo not connected.")
        return False

# ── Volume ─────────────────────────────────────────────────────
def set_volume(percent=40):
    global VOLUME
    VOLUME = max(0.1, min(2.0, percent / 100))
    print(f"Volume set to {percent}% (sox gain: {VOLUME})")

# ── TTS ────────────────────────────────────────────────────────
def speak(text):
    text = text.replace('"', '').replace("'", "").strip()
    if not text:
        return
    cmd = (f'echo "{text}" | python3 -m piper '
           f'--model {PIPER_MODEL} '
           f'--output_file {RESPONSE_WAV} 2>/dev/null')
    subprocess.run(cmd, shell=True)
    subprocess.run([
        "sox", RAW_WAV, RESPONSE_WAV,
        "pitch",  "-500",          # deeper voice (Optimus)
        "tempo",  "0.82",          # slower speech (0.8 = 80% speed)
        "reverb", "20",            # slight echo
        "bass",   "+9",            # boost bass
        "treble", "-5",            # reduce treble
        "vol",    str(VOLUME)      # volume control
    ], capture_output=True)

    subprocess.run(
        ["paplay", "--device", SINK, RESPONSE_WAV],
        capture_output=True
    )
# ── STT ────────────────────────────────────────────────────────
def record_and_transcribe():
    path = tempfile.mktemp(suffix=".wav")
    print(f"Recording {RECORD_SECS}s — speak now!")

    result = subprocess.run([
        "arecord",
        "-D", MIC_DEVICE,
        "-d", str(RECORD_SECS),
        "-f", "S16_LE",
        "-r", "16000",
        "-c", "1",
        "-t", "wav",
        path
    ], capture_output=True)

    if result.returncode != 0 or not os.path.exists(path):
        print("Mic error.")
        return None

    size = os.path.getsize(path)
    if size < 10000:
        print(f"Recording too small ({size} bytes) — mic may not be capturing.")
        os.remove(path)
        return None

    print("Transcribing...")
    try:
        segments, _ = stt.transcribe(
            path,
            beam_size    = 5,
            language     = "en",
            vad_filter   = False
        )
        text = " ".join([s.text for s in segments]).strip()
    except Exception as e:
        print(f"Transcription error: {e}")
        text = ""
    finally:
        if os.path.exists(path):
            os.remove(path)

    return text if text else None

# ── LLM streaming ──────────────────────────────────────────────
def chat(question):
    conversation.append({"role": "user", "content": question})
    print("\nAssistant: ", end="", flush=True)

    stream   = ollama.chat(
        model      = MODEL,
        messages   = conversation,
        stream     = True,
        options    = {"num_ctx": 512},
        keep_alive = "5m"
    )
    sentence = ""
    reply    = ""

    for chunk in stream:
        token     = chunk["message"]["content"]
        sentence += token
        reply    += token
        print(token, end="", flush=True)

        if any(sentence.rstrip().endswith(p) for p in [".", "!", "?", "\n"]):
            s = sentence.strip()
            if s:
                speak(s)
            sentence = ""

    if sentence.strip():
        speak(sentence.strip())

    print("\n")
    conversation.append({"role": "assistant", "content": reply})

# ── Servo command parser ────────────────────────────────────────
def parse_servo(text):
    keywords = ["move hand", "move servo", "rotate servo",
                "turn servo", "servo to", "move to", "rotate to"]
    if any(k in text.lower() for k in keywords):
        nums = re.findall(r'\d+', text)
        if nums:
            return int(nums[0])
    return None

# ── Init ───────────────────────────────────────────────────────
print("Loading Whisper STT model...")
stt = WhisperModel("base", device="cpu", compute_type="int8")
set_volume(90)

print("\nAssistant ready!")
print("  Enter        → speak")
print("  Type text    → text input")
print("  move hand 90 → servo to 90°")
print("  volume 80    → set volume")
print("  clear        → reset memory")
print("  quit         → exit\n")

# ── Main loop ──────────────────────────────────────────────────
try:
    while True:
        print("─" * 45)
        user_input = input("> ").strip()

        if user_input.lower() == "quit":
            speak("Goodbye!")
            print("Goodbye!")
            break

        elif user_input.lower() == "clear":
            conversation = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("Memory cleared.")
            continue

        elif user_input.lower().startswith("volume"):
            try:
                lvl = int(user_input.split()[1])
                set_volume(lvl)
                print(f"Volume → {lvl}%")
            except:
                print("Usage: volume 80")
            continue

        elif user_input == "":
            question = record_and_transcribe()
            if not question:
                print("Nothing heard — try again.")
                continue
            print(f"You said: {question}")

        else:
            question = user_input

        if not question:
            continue

        # servo command check
        degrees = parse_servo(question)
        if degrees is not None:
            msg = f"Moving servo to {degrees} degrees."
            print(f"Assistant: {msg}")
            speak(msg)
            move_servo(degrees)
            conversation.append({"role": "user",      "content": question})
            conversation.append({"role": "assistant",  "content": msg})
        else:
            chat(question)

except KeyboardInterrupt:
    print("\nStopped.")

finally:
    if _servo_available:
        try:
            lgpio.gpiochip_close(_h)
            print("GPIO closed.")
        except:
            pass
