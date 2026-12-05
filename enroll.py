import sys
import numpy as np
import sounddevice as sd
from core import get_embedding_from_array, save_voice

SAMPLE_RATE = 16000
CLIP_SECONDS = 8
NUM_CLIPS = 3

# Run like this:  python enroll.py Raj
name = sys.argv[1]

embeddings = []
for i in range(NUM_CLIPS):
    input(f"\n{name}, press Enter and speak for {CLIP_SECONDS} seconds (clip {i + 1}/{NUM_CLIPS})...")
    audio = sd.rec(int(CLIP_SECONDS * SAMPLE_RATE),
                   samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    embeddings.append(get_embedding_from_array(audio.flatten(), SAMPLE_RATE))

# Average the clips for a more stable fingerprint
save_voice(name, np.mean(embeddings, axis=0))