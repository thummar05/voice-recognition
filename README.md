# Voice Recognition Speaker Identification System

A real-time voice recognition system that can identify registered speakers from microphone input or audio files. The system uses SpeechBrain's pre-trained ECAPA-VOXCELB model to extract voice embeddings and compare them using cosine similarity.

## Project Structure

```
voicerecognitiontask/
├── api.py                  # FastAPI backend with all endpoints
├── core.py                 # Core speaker recognition logic
├── enroll.py               # CLI tool for enrolling new speakers
├── live.py                 # CLI tool for live microphone identification
├── recorder.py             # CLI tool for recording new people
├── frontendapp.py          # Streamlit web frontend
├── requirements.txt        # Python dependencies
├── pretrained_model/       # Downloaded SpeechBrain model
└── voices/                 # Registered voice embeddings (.npy files)
```

## Technology Stack

- **Python** - Core programming language
- **SpeechBrain** - Speaker recognition model (`speechbrain/spkrec-ecapa-voxceleb`)
- **Torchaudio** - Audio resampling and processing
- **Sounddevice** - Microphone audio capture
- **Soundfile** - Audio file I/O
- **NumPy** - Numerical operations and embeddings
- **FastAPI** - Web API framework
- **Uvicorn** - ASGI server
- **Streamlit** - Interactive web frontend

## Prerequisites

- Python 3.8 or higher
- Microphone (for live identification and enrollment)

## Installation

1. **Clone or navigate to the project directory:**
   ```bash
   git clone https://github.com/thummar05/voice-recognition.git
   cd voice-recognition
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   The following packages will be installed:
   - `speechbrain` - Speaker recognition library
   - `torchaudio` - Audio processing (comes with torch)
   - `sounddevice` - Microphone access
   - `soundfile` - Audio file reading/writing
   - `numpy` - Numerical computing
   - `fastapi` - API framework
   - `uvicorn` - ASGI server
   - `streamlit` - Web frontend

4. **First-time model download:**
   - When `core.py` runs for the first time, it will automatically download the pre-trained ECAPA-VOXCELB model from SpeechBrain (~1.5GB). The model will be stored in `pretrained_model/`.

## Running the Application

### Option 1: Full Streamlit Frontend (Recommended)

1. **Start the FastAPI backend:**
   ```bash
   uvicorn api:app --reload
   ```
   The API will be available at `http://127.0.0.1:8000`

2. **In a new terminal, start the Streamlit frontend:**
   ```bash
   streamlit run frontendapp.py
   ```
   The web interface will open at `http://localhost:8501`

3. **Using the interface:**
   - **Live tab**: Start live microphone identification, adjust the match threshold slider
   - **Register tab**: Enter a name, click "Record and register", speak into the microphone

### Option 2: CLI Tools

#### Enroll a new speaker:
```bash
python enroll.py "Name"
```
You'll be prompted to speak 3 times (8 seconds each). Average embeddings are saved.

#### Live identification from CLI:
```bash
python live.py
```
Press Ctrl+C to stop. Real-time speaker identification will print to console.

#### Using the recorder CLI:
```bash
python recorder.py
```
Interactive enrollment of new people.

### Option 3: API-only mode

Start just the FastAPI server:
```bash
uvicorn api:app --reload
```

Then make HTTP requests to the following endpoints:

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check |
| `/speakers` | GET | List registered speakers |
| `/speakers/{name}` | DELETE | Delete a registered speaker |
| `/identify` | POST | Identify speaker from uploaded WAV file |
| `/enroll/{name}` | POST | Enroll speaker from uploaded WAV file |
| `/enroll-mic/{name}` | POST | Enroll speaker from microphone input |
| `/live/start` | POST | Start live microphone identification |
| `/live/stop` | POST | Stop live mode |
| `/live/status` | GET | Get live identification status |

## How It Works

1. **Model**: Uses `speechbrain/spkrec-ecapa-voxceleb` - a speaker recognition model trained on VoxCeleb dataset

2. **Voice Embedding**: Converts audio to a 192-dimensional fingerprint (embedding) using the ECAPA-TDNN architecture

3. **Identification**: 
   - Computes cosine similarity between the input embedding and all stored embeddings
   - Returns the best match if similarity > threshold (default: 0.5)
   - Returns "Unknown" if no match exceeds the threshold

4. **Enrollment**:
   - Records audio from microphone
   - Extracts embeddings from multiple clips (3 clips by default)
   - Averages embeddings for stability
   - Saves the embedding as `.npy` file in `voices/` folder

## Configuration

- **Threshold**: Controls strictness of identification (0.2-0.9, default 0.5)
  - Lower values = more matches (more false positives)
  - Higher values = stricter matching (more false negatives)

- **Sample Rate**: 16000 Hz (standard for speech recognition)

- **Microphone Channels**: Mono (1 channel)

## Project Files Detail

- **`core.py`**: Heart of the system - model loading, embedding extraction, comparison logic
- **`api.py`**: FastAPI backend exposing all functionality as HTTP endpoints + live microphone thread
- **`frontendapp.py`**: Streamlit web UI with two tabs (Live + Register)
- **`enroll.py`**: CLI alternative for enrolling speakers
- **`live.py`**: CLI for live microphone identification
- **`recorder.py`**: CLI tool specifically for recording new people
- **`voices/`**: Directory where registered speaker embeddings are stored as `.npy` files