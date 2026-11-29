# 🛡️ AI Integrity Suite

### AI-Powered Multimodal Authenticity & Verification Platform

AI Integrity Suite is a multimodal AI application combining Computer Vision, Deep Learning, Audio Analysis, and Natural Language Processing (NLP) into a unified platform.

The project demonstrates how AI techniques can be used for handwritten digit recognition, audio signal analysis, voice anti-spoofing experimentation, and suspicious message/context analysis.

---

## 🚀 Features

### 🖼️ 1. Computer Vision — Handwritten Digit Recognition
- Recognizes handwritten digits from 0–9.
- Uses a Convolutional Neural Network (CNN).
- Trains using the MNIST dataset.
- Supports image uploading and prediction.
- Displays prediction confidence.

### 🎙️ 2. VoxDetect — Audio Analysis
- Supports uploaded audio recordings.
- Extracts audio characteristics such as:
  - Audio duration
  - Sample rate
  - RMS energy
  - Silence ratio
  - Pitch variation
  - Speaking-rate indicators
- Uses basic prosody-based heuristics.
- Evaluates call-context risk indicators.

### 🔊 3. Voice Anti-Spoofing
- Experimental audio classification pipeline.
- Uses MFCC and statistical audio features.
- Random Forest classifier baseline.
- Includes dataset preparation and model-training scripts.
- Designed for experimentation with the ASVspoof 2019 dataset.

### 🧠 4. NLP — Context Analysis
- Analyzes messages and transcripts.
- Uses TF-IDF text feature extraction.
- Uses Logistic Regression classification.
- Classifies text into suspicious or legitimate categories.
- Detects patterns associated with urgency, secrecy, financial requests, and sensitive-information requests.

---

## 🛠️ Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive application interface |
| TensorFlow / Keras | CNN digit-recognition model |
| Computer Vision | Image preprocessing and digit recognition |
| Deep Learning | CNN architecture |
| Librosa | Audio feature extraction |
| SoundFile | Audio processing |
| Scikit-learn | Machine learning and NLP |
| TF-IDF | Text feature extraction |
| Logistic Regression | NLP classification |
| Random Forest | Audio classification baseline |
| NumPy | Numerical operations |
| Pandas | Dataset handling |
| Pillow | Image processing |
| Pytest | Testing |

---

## 📂 Project Modules

The project contains:

- Unified Streamlit application
- Handwritten digit-recognition module
- VoxDetect audio-analysis module
- Voice anti-spoofing baseline module
- NLP context-analysis module
- Synthetic NLP demonstration dataset
- Voice dataset preparation scripts
- Voice detector training scripts
- Test modules
- Dependency configuration

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/sri872/AI-Integrity-Suite.git
cd AI-Integrity-Suite
```

### 2. Create a Virtual Environment

**macOS / Linux**

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run main.py
```

Open the local URL provided by Streamlit in your browser.

---

## 📊 Datasets

### MNIST

The MNIST handwritten digit dataset is loaded through TensorFlow/Keras when model training is initiated.

### NLP Dataset

The project includes a synthetic demonstration dataset for suspicious-context classification.

### ASVspoof 2019

The voice anti-spoofing training pipeline is designed to use the ASVspoof 2019 Logical Access dataset.

The original audio recordings are **not included in this repository**.

Dataset resources:

- Official website: https://www.asvspoof.org/index2019.html
- Edinburgh DataShare: https://datashare.ed.ac.uk/items/31074a11-b6f6-4e92-a4ad-07093f8c0c45

Dataset access and usage must follow the official terms.

---

## 🧪 Testing

The project includes tests for selected modules, including:

- NLP context analysis
- Voice dataset preparation
- VoxDetect functionality

Run the tests with:

```bash
pytest -v
```

---

## ⚠️ Limitations

AI Integrity Suite is an academic prototype intended for demonstration and experimentation.

- NLP training data is synthetic.
- Audio prosody analysis uses exploratory heuristics.
- The voice anti-spoofing model requires the appropriate dataset and training process.
- Advanced pretrained voice deepfake detection and voiceprint verification are not available unless their models and required data are separately integrated.
- Predictions and confidence values are not guarantees of authenticity.
- The application should not be used as the sole basis for financial, legal, security, or safety decisions.

---

## 🔮 Future Scope

- Integrate advanced speech deepfake-detection models.
- Improve voice anti-spoofing accuracy through benchmark training.
- Add consent-based voiceprint verification.
- Expand NLP datasets and evaluation.
- Improve model performance, explainability, and robustness.
- Add secure deployment and privacy features.
- Develop a more advanced multimodal risk-analysis system.

---

## 🎓 Project Objective

AI Integrity Suite demonstrates the integration of multiple AI disciplines into one application:

**Computer Vision + Deep Learning + Audio AI + Machine Learning + NLP**

The objective is to develop a unified platform for AI experimentation, learning, and responsible authenticity analysis.

---

## 👨‍💻 Repository

GitHub: https://github.com/sri872/AI-Integrity-Suite

---

> **Disclaimer:** This project is developed for educational and demonstration purposes. Experimental AI predictions should not be considered definitive evidence of fraud, impersonation, or authenticity.
