#!/usr/bin/env python3
"""Validate local ASVspoof2019 LA files and build a manifest without copying audio."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "voice" / "asvspoof2019_LA"
OUT = ROOT / "data" / "voice" / "manifest.csv"
SPLITS = ("train", "dev", "eval")


def locate_protocol(split_dir: Path, split: str):
    candidates = list(split_dir.glob("*.txt")) + list(split_dir.glob("**/*.txt"))
    for p in candidates:
        if "protocol" in p.name.lower() or "cm." in p.name.lower() or split in p.name.lower():
            return p
    return None


def parse_protocol_line(line):
    parts = line.strip().split()
    if len(parts) < 2:
        return None
    # Official CM protocol: speaker, utterance ID, optional system ID, key.
    utterance = parts[1] if len(parts) >= 4 else parts[0]
    label_token = parts[-1].lower()
    if label_token not in {"bonafide", "bona-fide", "spoof"}:
        return None
    label = "real" if label_token.startswith("bona") else "fake"
    attack = parts[-2] if len(parts) >= 4 else "-"
    return utterance, label, attack


def main():
    rows = []
    missing_splits = []
    for split in SPLITS:
        folder = DATA_ROOT / split
        if not folder.exists():
            missing_splits.append(split)
            continue
        protocol = locate_protocol(folder, split)
        if not protocol:
            missing_splits.append(f"{split} protocol")
            continue
        audio_dirs = [folder / "flac", folder / "wav", folder]
        audio_index = {}
        for audio_root in audio_dirs:
            if audio_root.exists():
                for candidate in audio_root.rglob("*.flac"):
                    audio_index.setdefault(candidate.stem, candidate)
                for candidate in audio_root.rglob("*.wav"):
                    audio_index.setdefault(candidate.stem, candidate)
        for line in protocol.read_text(errors="ignore").splitlines():
            parsed = parse_protocol_line(line)
            if not parsed:
                continue
            utt, label, attack = parsed
            audio = audio_index.get(utt)
            if audio:
                rows.append({"split": split, "path": str(audio.relative_to(ROOT)), "utterance": utt,
                            "label": label, "attack": attack})
    if not rows:
        print("No ASVspoof audio/protocol data found. See data/voice/README.md for setup.")
        raise SystemExit(2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "path", "utterance", "label", "attack"])
        writer.writeheader(); writer.writerows(rows)
    counts = {}
    for row in rows:
        counts[(row["split"], row["label"])] = counts.get((row["split"], row["label"]), 0) + 1
    print(f"Manifest created: {OUT} ({len(rows)} audio files)")
    for key, count in sorted(counts.items()):
        print(f"{key[0]:>4} / {key[1]:>4}: {count}")
    if missing_splits:
        print("Missing/incomplete splits:", ", ".join(missing_splits))

if __name__ == "__main__":
    main()
