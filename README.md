# Multimodal Emotion Recognition System

An enterprise-grade research application for **Multimodal Emotion Recognition** combining dual-stream acoustic (audio) and facial (visual) machine learning models with weighted ensemble decision fusion.

Developed as a university capstone project, this application provides both **offline video file evaluation** and **real-time live stream inference** via webcam and microphone.

---

## 🌟 Key Features

- **Offline File Analysis**: Upload pre-recorded video clips (`.mp4`, `.avi`, `.mov`) for comprehensive audio-visual feature extraction and emotion classification.
- **Real-Time Stream Detection**: Continuously stream webcam frames and microphone audio chunks to perform live emotion tracking with sliding temporal frame buffering (8 frames).
- **Dual-Stream ML Pipeline**:
  - **Audio Pipeline**: Preprocesses acoustic audio (silence trimming, 16kHz resampling, amplitude normalization) and extracts 422-dimensional feature vectors (STFT, MFCCs + deltas, Chroma, Mel-Spectrogram, Spectral Contrast, Tonnetz, RMS, ZCR).
  - **Visual Pipeline**: Processes video frames into 128x128 grayscale representations and computes 1000-dimensional feature vectors using Histogram of Oriented Gradients (HOG), Farneback Optical Flow, and temporal statistics (mean, standard deviation, delta).
- **Weighted Ensemble Decision Fusion**: Synthesizes probability distributions from both modalities ($50\%\text{ Audio} + 50\%\text{ Video}$) to produce robust consensus classifications.
- **Enterprise UI Dashboard**: Minimal academic design built with Bootstrap 5, Bootstrap Icons, and Inter typography.

---

## 📁 Project Structure

```text
ML_UI/
├── app.py                      # Flask web application & REST API routes
├── requirements.txt            # Python package dependencies
├── test_models.py              # Test suite for model loading & pipeline verification
├── model/
│   ├── loader.py               # Model component loader & WeightedEnsembleModel definition
│   ├── model_audio/            # Trained Audio model (model.pkl, scaler, encoder)
│   └── model_images/           # Trained Video model (weighted_ensemble_model.pkl, scaler, PCA, selector)
├── pipelines/
│   ├── audio_pipeline.py       # Audio feature extraction (file-based & in-memory)
│   └── video_pipeline.py       # Video feature extraction (file-based & in-memory)
├── templates/
│   ├── index.html              # Dashboard for offline video file analysis
│   └── realtime.html           # Dashboard for live real-time detection
└── uploads/                    # Temporary storage for uploaded video files
```

---

## 🛠️ Installation & Setup

### Prerequisites
- **Python 3.9+**
- **pip** package manager

### 1. Clone or Navigate to Project Directory
```bash
cd ML_UI
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Verify Model Artifacts & Pipelines (Optional)
```bash
python test_models.py
```

### 4. Launch the Application
```bash
python app.py
```
Access the application in your browser at: `http://127.0.0.1:5000`

---

## 📡 REST API Reference

### Real-Time Prediction Endpoint

`POST /api/predict_realtime`

Accepts a single webcam frame (JPEG/Base64 or multipart) and audio chunk (WebM/WAV or multipart) and returns real-time emotion predictions in memory without writing data to disk.

#### Request Formats

**Multipart Form-Data:**
- `frame`: Image file (`.jpg`, `.png`)
- `audio`: Audio file (`.webm`, `.wav`)

**JSON Payload:**
```json
{
  "image": "data:image/jpeg;base64,...",
  "audio": "data:audio/webm;base64,..."
}
```

#### Example Response (`200 OK`)
```json
{
  "timestamp": "2026-07-20T22:37:07.687384",
  "audio_prediction": "sad",
  "video_prediction": "neutral",
  "ensemble_prediction": "neutral",
  "audio_probabilities": {
    "angry": 0.14,
    "calm": 0.08,
    "disgust": 0.06,
    "fear": 0.07,
    "happy": 0.11,
    "neutral": 0.08,
    "sad": 0.41,
    "surprise": 0.01
  },
  "video_probabilities": {
    "angry": 0.0,
    "calm": 0.0,
    "disgust": 0.0,
    "fearful": 0.0,
    "happy": 0.0,
    "neutral": 0.75,
    "sad": 0.25,
    "surprised": 0.0
  }
}
```

---

## 💻 Multimodal Emotion Classes

Supported emotional classifications:
- `neutral`
- `calm`
- `happy`
- `sad`
- `angry`
- `fearful`
- `disgust`
- `surprised`

---

## 🎓 Capstone Project Credits

- **Group**: Nhom07
- **Course**: HM Project — AI & Machine Learning UI Module
