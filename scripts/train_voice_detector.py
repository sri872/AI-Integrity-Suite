#!/usr/bin/env python3
import argparse
import logging
import sys

from app.modules.voice_detector import train_from_manifest

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Train the MFCC + Random Forest voice anti-spoofing baseline on ASVspoof 2019 LA."
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional path to manifest.csv (defaults to data/voice/manifest.csv).",
    )
    args = parser.parse_args()

    try:
        results = train_from_manifest(manifest_path=args.manifest)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        sys.exit(2)

    print(f"Development accuracy: {results['accuracy']:.4f}")
    print(f"Training samples: {results['train_count']} | Development samples: {results['dev_count']}")
    print("Classification report:")
    for label, metrics in results["report"].items():
        if isinstance(metrics, dict):
            print(f"  {label}: {metrics}")
    print("Model saved:", results["model_path"])


if __name__ == "__main__":
    main()
