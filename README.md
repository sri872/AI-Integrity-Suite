# AI Integrity Suite

One Streamlit application combining:

- **Computer Vision / Deep Learning:** MNIST handwritten-digit CNN (TensorFlow/Keras).
- **Audio AI:** VoxDetect signal/prosody analysis and a dataset-trained anti-spoof baseline (MFCC features + Random Forest).
- **NLP:** TF-IDF + Logistic Regression suspicious/legitimate text classification using the included educational CSV dataset.

## Dataset status

- **MNIST:** Automatically fetched by TensorFlow when the user trains the digit model.
- **NLP context dataset:** `data/voice_context_dataset.csv` is bundled. It is synthetic and only for demonstrations.
- **Voice anti-spoof dataset:** Setup, manifest-preparation, and training/evaluation pipeline for **ASVspoof 2019 Logical Access (LA)** are included. The raw archive is not bundled because it is multi-gigabyte and is distributed by its dataset maintainers. Follow `data/voice/README.md` to obtain it and place files locally.

## Voice dataset setup

1. Obtain the ASVspoof 2019 LA dataset from the official source and follow its access/license terms.
2. Arrange audio and protocol files under `data/voice/asvspoof2019_LA/{train,dev,eval}` as described in the dataset guide.
3. Prepare manifest:
   ```bash
   python scripts/prepare_voice_dataset.py
   ```
4. Train/evaluate the baseline on official train/dev splits:
   ```bash
   python scripts/train_voice_detector.py
   ```
   The trained baseline is saved as `models/voice_antispoof_baseline.pkl` and is automatically used by the VoxDetect UI when present.

The MFCC + Random Forest baseline is educational and experimental. It is not a proof of real/fake authenticity or a production fraud detector. The official evaluation split is not used for training.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app/main.py
```

## Tests

```bash
python -m pytest -q
```

## GitHub

Do not commit raw voice archives, trained model binaries, or personal audio. The `.gitignore` excludes generated models and dataset audio.
