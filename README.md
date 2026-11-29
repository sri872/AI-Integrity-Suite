# Voice Anti-Spoofing Dataset

## Dataset selected: ASVspoof 2019 Logical Access (LA)

ASVspoof 2019 LA is a research benchmark with bona-fide (genuine) and spoofed speech, including text-to-speech and voice-conversion attacks. Its official train/dev/evaluation partitions use speaker-disjoint splits and are suitable for a baseline anti-spoofing experiment.

**The raw recordings are not bundled in this repository**: the official archive is multi-gigabyte and access/download is handled by the dataset maintainers. The dataset's official registration/download instructions and license must be followed.

Official source: https://www.asvspoof.org/index2019.html
Edinburgh DataShare record: https://datashare.ed.ac.uk/items/31074a11-b6f6-4e92-a4ad-07093f8c0c45

## Expected local layout

Extract the Logical Access archive so the project contains:

```
data/voice/asvspoof2019_LA/
  train/flac/*.flac
  train/protocol.txt
  dev/flac/*.flac
  dev/protocol.txt
  eval/flac/*.flac
  eval/protocol.txt
```

Protocol files can be named `ASVspoof2019.LA.cm.train.trn.txt`, `ASVspoof2019.LA.cm.dev.trl.txt`, and `ASVspoof2019.LA.cm.eval.trl.txt`; the training script can discover them recursively.

## Preparation and training

1. Download the official ASVspoof 2019 LA archive from its source and follow its terms.
2. Extract the audio and protocol files into the expected layout above.
3. Run `python scripts/prepare_voice_dataset.py` to validate files and create `data/voice/manifest.csv`.
4. Run `python scripts/train_voice_detector.py` to train a reproducible MFCC/statistical-feature baseline and evaluate it on the official development split.

The project uses train for fitting and dev for evaluation; it does not train on evaluation labels. The baseline is a research/demo model and is not a guarantee against current voice cloning systems or real-world fraud.
