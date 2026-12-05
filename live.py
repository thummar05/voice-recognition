import numpy as np
import sounddevice as sd
from core import identify_from_array

SAMPLE_RATE = 16000
CHUNK_SECONDS = 2        # how much audio to listen to each time
SILENCE_LEVEL = 0.005    # below this volume = nobody is speaking
THRESHOLD = 0.5          # below this score = "Unknown"

print("Listening from the microphone... press Ctrl+C to stop\n")

try:
    while True:
        # 1. Record a short chunk from the mic
        audio = sd.rec(int(CHUNK_SECONDS * SAMPLE_RATE),
                       samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        sd.wait()
        audio = audio.flatten()

        # 2. Skip if nobody is speaking
        if np.abs(audio).mean() < SILENCE_LEVEL:
            print("(silence)")
            continue

        # 3. Identify directly from the audio (no file needed)
        name, score = identify_from_array(audio, SAMPLE_RATE, THRESHOLD)
        print(f"Current speaker: {name}  (score: {score:.2f})")

except KeyboardInterrupt:
    print("\nStopped.")