import os
import shutil
import threading
import time

import numpy as np
import sounddevice as sd
from fastapi import FastAPI, UploadFile, File, HTTPException

from core import (
    identify,
    enroll,
    identify_from_array,
    get_embedding_from_array,
    save_voice,
    VOICES_FOLDER,
)

app = FastAPI(title="Speaker Identification")

SAMPLE_RATE = 16000
SILENCE_LEVEL = 0.005

# ------------------------------------------------------------------
# Shared "live" state. The background thread writes to it,
# and the /live/status endpoint reads from it.
# ------------------------------------------------------------------
live = {"running": False, "speaker": "-", "score": 0.0, "history": []}
stop_event = threading.Event()


def record(seconds):
    """Record from the server's microphone and return a flat numpy array."""
    audio = sd.rec(int(seconds * SAMPLE_RATE),
                   samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    return audio.flatten()


def live_worker(my_stop, threshold, chunk_seconds):
    """Runs in the background: listen -> identify -> update state -> repeat."""
    while not my_stop.is_set():
        audio = record(chunk_seconds)

        if np.abs(audio).mean() < SILENCE_LEVEL:
            live["speaker"] = "(silence)"
            live["score"] = 0.0
            continue

        name, score = identify_from_array(audio, SAMPLE_RATE, threshold)
        live["speaker"] = name
        live["score"] = round(score, 2)
        live["history"].append(
            {"time": time.strftime("%H:%M:%S"), "speaker": name, "score": round(score, 2)}
        )
        live["history"] = live["history"][-10:]  # keep only the last 10


# ------------------------------------------------------------------
# Basic endpoints
# ------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/speakers")
def list_speakers():
    names = [f.replace(".npy", "") for f in os.listdir(VOICES_FOLDER) if f.endswith(".npy")]
    return {"speakers": sorted(names)}


@app.delete("/speakers/{name}")
def delete_speaker(name: str):
    path = os.path.join(VOICES_FOLDER, f"{name}.npy")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Speaker not found")
    os.remove(path)
    return {"message": f"{name} deleted"}


# ------------------------------------------------------------------
# File-based endpoints (still available)
# ------------------------------------------------------------------
@app.post("/identify")
async def identify_speaker(file: UploadFile = File(...)):
    with open("temp_upload.wav", "wb") as f:
        shutil.copyfileobj(file.file, f)
    name, score = identify("temp_upload.wav")
    return {"speaker": name, "score": round(score, 2)}


@app.post("/enroll/{name}")
async def enroll_speaker(name: str, file: UploadFile = File(...)):
    with open("temp_upload.wav", "wb") as f:
        shutil.copyfileobj(file.file, f)
    enroll(name, "temp_upload.wav")
    return {"message": f"{name} enrolled"}


# ------------------------------------------------------------------
# Register a new person using the microphone
# ------------------------------------------------------------------
@app.post("/enroll-mic/{name}")
def enroll_from_mic(name: str, seconds: int = 15):
    if live["running"]:
        raise HTTPException(status_code=409, detail="Stop live mode before registering.")

    audio = record(seconds)  # blocks until recording is finished

    if np.abs(audio).mean() < SILENCE_LEVEL:
        raise HTTPException(status_code=400, detail="Could not hear anything. Speak louder.")

    # Split into 3 parts, make a fingerprint of each, then average them
    parts = np.array_split(audio, 3)
    embeddings = [get_embedding_from_array(p, SAMPLE_RATE) for p in parts]
    save_voice(name, np.mean(embeddings, axis=0))
    return {"message": f"{name} registered"}


# ------------------------------------------------------------------
# LIVE endpoints
# ------------------------------------------------------------------
@app.post("/live/start")
def live_start(threshold: float = 0.5, chunk_seconds: float = 2.0):
    global stop_event

    if live["running"]:
        return {"message": "Already running"}
    if not any(f.endswith(".npy") for f in os.listdir(VOICES_FOLDER)):
        raise HTTPException(status_code=400, detail="No registered speakers yet.")

    stop_event = threading.Event()          # a fresh stop switch for this run
    live.update(running=True, speaker="(listening...)", score=0.0, history=[])
    threading.Thread(
        target=live_worker,
        args=(stop_event, threshold, chunk_seconds),
        daemon=True,
    ).start()
    return {"message": "Live mode started"}


@app.post("/live/stop")
def live_stop():
    stop_event.set()
    live["running"] = False
    live["speaker"] = "-"
    return {"message": "Live mode stopped"}


@app.get("/live/status")
def live_status():
    return live