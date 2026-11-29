#!/usr/bin/env python3
"""Validate local ASVspoof2019 LA files and build a manifest without copying audio."""
import csv
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "voice" / "asvspoof2019_LA"
OUT = ROOT / "data" / "voice" / "manifest.csv"
SPLITS = ("train", "dev", "eval")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def locate_protocol(split_dir: Path, split: str):
    candidates = sorted(set(split_dir.glob("*.txt")) | set(split_dir.glob("**/*.txt")))
    # Prefer official ASVspoof CM protocol filenames first.
    prioritized = sorted(
        candidates,
        key=lambda p: (
            0 if "cm." in p.name.lower() or "protocol" in p.name.lower() else 1,
            0 if split.lower() in p.name.lower() else 1,
            len(str(p)),
        ),
    )
    for p in prioritized:
        name = p.name.lower()
        if "readme" in name or "license" in name:
            continue
        if "protocol" in name or "cm." in name or split.lower() in name:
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


def parse_protocol_line_with_speaker(line):
    parsed = parse_protocol_line(line)
    if not parsed:
        return None
    parts = line.strip().split()
    speaker = parts[0] if len(parts) >= 4 else ""
    utterance, label, attack = parsed
    return speaker, utterance, label, attack


def build_manifest(data_root: Path = DATA_ROOT, out_path: Path = OUT, root_dir: Path = ROOT):
    rows = []
    missing_splits = []
    empty_audio_files = 0
    missing_audio_files = 0
    seen_utterances = {}
    split_speakers = {split: set() for split in SPLITS}

    for split in SPLITS:
        folder = data_root / split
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
                for ext in ("*.flac", "*.wav"):
                    for candidate in audio_root.rglob(ext):
                        if candidate.stat().st_size == 0:
                            empty_audio_files += 1
                            continue
                        audio_index.setdefault(candidate.stem, candidate)

        split_seen = set()
        for line in protocol.read_text(errors="ignore").splitlines():
            parsed = parse_protocol_line_with_speaker(line)
            if not parsed:
                continue
            speaker, utt, label, attack = parsed
            if utt in split_seen:
                continue
            split_seen.add(utt)

            if utt in seen_utterances and seen_utterances[utt] != split:
                logger.warning(
                    "Utterance %s appears in both '%s' and '%s'; skipping duplicate to prevent leakage.",
                    utt, seen_utterances[utt], split,
                )
                continue

            audio = audio_index.get(utt)
            if not audio:
                missing_audio_files += 1
                continue

            seen_utterances[utt] = split
            if speaker:
                split_speakers[split].add(speaker)
            try:
                rel_path = str(audio.relative_to(root_dir))
            except ValueError:
                rel_path = str(audio)

            rows.append({
                "split": split,
                "path": rel_path,
                "utterance": utt,
                "speaker": speaker,
                "label": label,
                "attack": attack,
            })

    if not rows:
        raise FileNotFoundError(
            "No ASVspoof audio/protocol data found. See data/voice/README.md for setup."
        )

    # Check for speaker overlap across splits (dataset leakage check).
    leakage_warnings = []
    split_names = [s for s in SPLITS if split_speakers[s]]
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            overlap = split_speakers[s1] & split_speakers[s2]
            if overlap:
                msg = f"Speaker overlap detected between {s1} and {s2}: {len(overlap)} speaker(s)."
                leakage_warnings.append(msg)
                logger.warning(msg)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "path", "utterance", "speaker", "label", "attack"]
        )
        writer.writeheader()
        writer.writerows(rows)

    counts = {}
    for row in rows:
        counts[(row["split"], row["label"])] = counts.get((row["split"], row["label"]), 0) + 1

    return {
        "manifest_path": str(out_path),
        "total_rows": len(rows),
        "counts": counts,
        "missing_splits": missing_splits,
        "empty_audio_files": empty_audio_files,
        "missing_audio_files": missing_audio_files,
        "leakage_warnings": leakage_warnings,
    }


def main():
    try:
        summary = build_manifest()
    except FileNotFoundError as exc:
        logger.error(str(exc))
        raise SystemExit(2)

    logger.info("Manifest created: %s (%d audio files)", summary["manifest_path"], summary["total_rows"])
    for key, count in sorted(summary["counts"].items()):
        logger.info("%4s / %4s: %d", key[0], key[1], count)
    if summary["missing_splits"]:
        logger.info("Missing/incomplete splits: %s", ", ".join(summary["missing_splits"]))
    if summary["empty_audio_files"]:
        logger.warning("Skipped %d empty (0-byte) audio files.", summary["empty_audio_files"])
    if summary["missing_audio_files"]:
        logger.warning("Protocol entries missing audio files on disk: %d", summary["missing_audio_files"])


if __name__ == "__main__":
    main()
