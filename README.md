# AI Integrity Suite

A unified Streamlit application combining Computer Vision, Audio Signal Analysis, Voice Anti-Spoofing, and NLP Context Analysis for student project demonstration on macOS (Apple Silicon / Python 3.12).

---

## Project Overview

AI Integrity Suite brings together four modules under one interface:
1. **MNIST Digit Recognition** — TensorFlow/Keras CNN for handwritten digit classification with aspect-preserving 28x28 normalization.
2. **VoxDetect Audio Signal Analysis** — Real acoustic feature extraction, waveform & log-mel spectrogram visualization, and transparent prosody/call-context heuristics.
3. **Voice Anti-Spoofing Baseline** — Reproducible MFCC + Random Forest pipeline designed for the ASVspoof 2019 Logical Access (LA) dataset.
4. **NLP Context Analysis** — TF-IDF + Logistic Regression demonstration classifier trained on a bundled 60-sample synthetic dataset, paired with rule-based suspicious pattern indicators.

---

## Features

- **System Overview Dashboard:** Live local status of trained models, datasets, and active vs. unavailable signals.
- **Digit Recognition:**
  - Supports PNG, JPG, and JPEG images (grayscale, RGB, RGBA with transparency, light or dark backgrounds, any aspect ratio).
  - Displays the normalized 28x28 MNIST input preview alongside the original upload.
  - Reports predicted digit, model confidence, and top-3 alternative predictions.
  - Saves trained weights (`models/digit_model.keras`) and recorded metrics (`models/digit_model_meta.json`) to avoid unnecessary retraining.
- **VoxDetect Audio:**
  - Validates uploads (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`), file size limits, empty/corrupt files, and silent clips.
  - Measures duration, sample rate, channels, RMS energy, silence ratio, pitch variation, speaking-rate proxy, and spectral centroid.
  - Renders waveform and log-mel spectrogram plots.
- **NLP Context Analysis:**
  - Classifies transcripts as `suspicious` or `legitimate`.
  - Highlights matched linguistic risk categories (urgency, secrecy, financial requests, credential requests, threats) and top model-contributing terms.
- **Voice Anti-Spoofing Pipeline:**
  - Protocol validation, speaker/utterance leakage checks, manifest generation, and train/dev evaluation.

---

## Technology Stack

- **UI:** Streamlit
- **Computer Vision:** TensorFlow / Keras, Pillow, NumPy
- **Audio DSP & Visualization:** Librosa, SoundFile, Matplotlib
- **NLP & Anti-Spoofing Baseline:** scikit-learn, pandas
- **Testing:** pytest

---

## Model Status

| Module | Type | Current Status | Notes |
| --- | --- | --- | --- |
| **MNIST Digit CNN** | Trained Deep Learning (Keras) | Trained (`models/digit_model.keras`) | Recorded 98.75% test accuracy (3 epochs, 60k train / 10k test). |
| **VoxDetect Signals** | Acoustic DSP + Heuristics | Active | Wav2Vec2 deepfake & voiceprint weights are **not** bundled or integrated. |
| **Voice Anti-Spoof** | MFCC + Random Forest | Trained (`models/voice_antispoof_baseline.pkl`) | Recorded 94.07% dev accuracy (25,380 train / 24,844 dev; bonafide recall 45.60%, spoof recall 99.61%). |
| **NLP Context** | TF-IDF + Logistic Regression | Demo Ready | Trained on 60 bundled synthetic samples (`data/voice_context_dataset.csv`). |

---

## Installation (Python 3.12)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Note for macOS:** If `python3.12` is on `PATH` as `python3`, you can use `python3 -m venv .venv`.

---

## Running the Application

```bash
source .venv/bin/activate
streamlit run app/main.py
```

The app will open in your browser at `http://localhost:8501`.

---

## Testing

Run the automated test suite with `pytest`:

```bash
source .venv/bin/activate
python -m pytest -q
```

---

## Dataset Preparation

- **MNIST:** Automatically downloaded by TensorFlow on first training run from the **Digit Recognition** tab.
- **NLP Context Dataset:** Bundled at `data/voice_context_dataset.csv` (60 synthetic examples).
- **ASVspoof 2019 LA (Voice Anti-Spoofing):**
  1. Obtain the official ASVspoof 2019 Logical Access archive from [asvspoof.org](https://www.asvspoof.org/index2019.html) or [Edinburgh DataShare](https://datashare.ed.ac.uk/items/31074a11-b6f6-4e92-a4ad-07093f8c0c45).
  2. Extract files into `data/voice/asvspoof2019_LA/{train,dev,eval}` as described in `data/voice/README.md`.
  3. Generate and validate the manifest (checks for missing/empty audio and speaker/utterance leakage):
     ```bash
     python scripts/prepare_voice_dataset.py
     ```

---

## Training Instructions

1. **MNIST Digit CNN:**
   - Open the **Digit Recognition** tab in Streamlit, expand **Model Training Controls**, choose epochs (default `2`), and click **Train MNIST model**.
2. **Voice Anti-Spoofing Baseline:**
   - After running `scripts/prepare_voice_dataset.py`, run:
     ```bash
     python scripts/train_voice_detector.py
     ```
   - The trained model is saved to `models/voice_antispoof_baseline.pkl` and automatically detected by the **VoxDetect Audio** tab.

---

## Project Structure

```text
AI-Integrity-Suite-starter/
├── app/
│   ├── main.py                        # Streamlit UI & Overview dashboard
│   └── modules/
│       ├── context_nlp.py             # TF-IDF + LogReg & linguistic risk indicators
│       ├── digit_recognition.py       # MNIST CNN & image preprocessing
│       ├── voice_detector.py          # MFCC + Random Forest anti-spoof baseline
│       └── voxdetect.py               # Audio validation, DSP metrics & plots
├── data/
│   ├── voice/
│   │   ├── README.md                  # ASVspoof 2019 LA setup guide
│   │   └── asvspoof2019_LA/           # Local dataset splits (not bundled)
│   └── voice_context_dataset.csv      # 60-sample synthetic NLP dataset
├── models/                            # Saved models & metadata (git-ignored)
├── scripts/
│   ├── prepare_voice_dataset.py       # Manifest builder & leakage checker
│   └── train_voice_detector.py        # CLI training script
├── tests/
│   ├── test_context_nlp.py
│   ├── test_digit_recognition.py
│   ├── test_voice_dataset.py
│   └── test_voxdetect.py
├── requirements.txt
└── README.md
```

---

## Screenshots

### Overview Dashboard
![Overview Dashboard](docs/screenshots/overview.png)

### Digit Recognition
![Digit Recognition](docs/screenshots/digit_recognition.png)

### VoxDetect Audio
![VoxDetect Audio](docs/screenshots/voxdetect_audio.png)

### NLP Context Analysis
![NLP Context Analysis](docs/screenshots/nlp_context.png)

### About & Honest Limitations
![About](docs/screenshots/about.png)

---

## Honest Limitations

- **No fabricated metrics:** Accuracy and confidence values are shown only from actual model evaluations.
- **Unavailable deepfake/voiceprint models:** The Wav2Vec2 deepfake detector and speaker voiceprint enrollment described in the reference presentation are not included; VoxDetect reports `INCOMPLETE ANALYSIS` for combined risk rather than inventing scores.
- **Synthetic NLP dataset:** The 60-sample CSV dataset is for classroom demonstration only and does not generalize to real-world fraud detection.
- **Baseline voice anti-spoofing:** The MFCC + Random Forest baseline is an educational benchmark on ASVspoof 2019 LA and is not a production guarantee against modern voice cloning.
