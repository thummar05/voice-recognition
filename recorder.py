import os
import numpy as np
import sounddevice as sd
from core import get_embedding_from_array, save_voice, VOICES_FOLDER

SAMPLE_RATE = 16000
CLIP_SECONDS = 8     # length of each recording
NUM_CLIPS = 3        # more clips = better accuracy
SILENCE_LEVEL = 0.005


def record_clip(seconds):
    """Record from the mic and return the audio."""
    audio = sd.rec(int(seconds * SAMPLE_RATE),
                   samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    return audio.flatten()


def record_new_person():
    name = input("\nEnter the new person's name (or press Enter to quit): ").strip()
    if name == "":
        return False

    # Warn if this name is already registered
    if os.path.exists(os.path.join(VOICES_FOLDER, f"{name}.npy")):
        answer = input(f"{name} already exists. Overwrite? (y/n): ").lower()
        if answer != "y":
            return True

    embeddings = []
    i = 0
    while i < NUM_CLIPS:
        input(f"Press Enter, then {name} should speak for {CLIP_SECONDS} seconds "
              f"(clip {i + 1}/{NUM_CLIPS})...")
        print("Recording...")
        audio = record_clip(CLIP_SECONDS)

        # Redo the clip if the mic heard nothing
        if np.abs(audio).mean() < SILENCE_LEVEL:
            print("Could not hear anything. Please speak louder and try again.")
            continue

        embeddings.append(get_embedding_from_array(audio, SAMPLE_RATE))
        print("Done.")
        i += 1

    # Average the clips into one stable voice fingerprint
    save_voice(name, np.mean(embeddings, axis=0))
    print(f"{name} is registered!")
    return True


print("=== Voice Recorder: register new people ===")
print("Tip: tell them to talk normally (read a paragraph or tell a story).")

while record_new_person():
    pass

print("\nFinished. Registered people:")
for file in sorted(os.listdir(VOICES_FOLDER)):
    if file.endswith(".npy"):
        print(" -", file.replace(".npy", ""))