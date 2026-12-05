import os
import numpy as np
import torch
import torchaudio
import soundfile as sf
from speechbrain.inference.speaker import EncoderClassifier

# Load the pre-trained model (downloads automatically the first time)
model = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_model",
    run_opts={"device": "cpu"},  # run on CPU to avoid Mac GPU (mps) issues
)

VOICES_FOLDER = "voices"
os.makedirs(VOICES_FOLDER, exist_ok=True)


# ---------- Voice fingerprint ----------

def get_embedding_from_array(audio, sample_rate=16000):
    """Turn raw audio (numpy array) into a voice fingerprint.
    This is what the LIVE mic mode uses (no file needed)."""
    audio = np.asarray(audio, dtype="float32")

    # If audio is 2D (samples, channels), average into mono
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # numpy -> torch tensor with shape (1, samples)
    signal = torch.from_numpy(audio).unsqueeze(0)

    # The model expects 16000 Hz audio
    if sample_rate != 16000:
        signal = torchaudio.functional.resample(signal, sample_rate, 16000)

    embedding = model.encode_batch(signal)
    return embedding.squeeze().detach().cpu().numpy()


def get_embedding(audio_path):
    """Same thing, but reads from a .wav file (used by the API)."""
    audio, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    return get_embedding_from_array(audio, sample_rate)


# ---------- Compare ----------

def cosine_similarity(a, b):
    """How similar are two fingerprints? 1.0 = identical, 0 = unrelated."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def save_voice(name, embedding):
    np.save(os.path.join(VOICES_FOLDER, f"{name}.npy"), embedding)
    print(f"Saved voice of {name}")


def find_best_match(new_voice, threshold=0.5):
    """Compare a fingerprint with all saved voices. Returns (name, score)."""
    best_name = "Unknown"
    best_score = -1

    for file in os.listdir(VOICES_FOLDER):
        if file.endswith(".npy"):
            name = file.replace(".npy", "")
            saved_voice = np.load(os.path.join(VOICES_FOLDER, file))
            score = cosine_similarity(new_voice, saved_voice)
            if score > best_score:
                best_score = score
                best_name = name

    if best_score < threshold:
        return "Unknown", best_score
    return best_name, best_score


# ---------- Easy functions to use ----------

def enroll(name, audio_path):
    """Register a person from a .wav file."""
    save_voice(name, get_embedding(audio_path))


def identify(audio_path, threshold=0.5):
    """Who is speaking in this .wav file?"""
    return find_best_match(get_embedding(audio_path), threshold)


def identify_from_array(audio, sample_rate=16000, threshold=0.5):
    """Who is speaking in this raw mic audio?"""
    return find_best_match(get_embedding_from_array(audio, sample_rate), threshold)