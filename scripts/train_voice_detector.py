#!/usr/bin/env python3
from app.modules.voice_detector import train_from_manifest

if __name__ == "__main__":
    results = train_from_manifest()
    print(f"Development accuracy: {results['accuracy']:.4f}")
    print(f"Training samples: {results['train_count']} | Development samples: {results['dev_count']}")
    print("Classification report:")
    for label, metrics in results["report"].items():
        if isinstance(metrics, dict):
            print(label, metrics)
    print("Model saved:", results["model_path"])
