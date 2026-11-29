import numpy as np
import pytest
import soundfile as sf

from app.modules import voice_detector as vd
from scripts.prepare_voice_dataset import build_manifest, parse_protocol_line


def test_protocol_bonafide_line():
    parsed = parse_protocol_line("speaker1 LA_T_0001 - - bonafide")
    assert parsed == ("LA_T_0001", "real", "-")


def test_protocol_spoof_line():
    parsed = parse_protocol_line("speaker1 LA_T_0002 - A01 spoof")
    assert parsed == ("LA_T_0002", "fake", "A01")


def test_protocol_rejects_unlabeled_line():
    assert parse_protocol_line("speaker1 LA_E_0003 - - -") is None


def test_build_manifest_and_speaker_leakage_warning(tmp_path):
    data_root = tmp_path / "asvspoof2019_LA"
    for split, rows in [
        ("train", [("SPK_SHARED", "UTT_T1", "bonafide", "-"), ("SPK_1", "UTT_T2", "spoof", "A01")]),
        ("dev", [("SPK_SHARED", "UTT_D1", "bonafide", "-"), ("SPK_2", "UTT_D2", "spoof", "A02")]),
    ]:
        flac_dir = data_root / split / "flac"
        flac_dir.mkdir(parents=True)
        proto_lines = []
        for spk, utt, key, atk in rows:
            sf.write(flac_dir / f"{utt}.wav", np.zeros(1600, dtype=np.float32), 16000)
            proto_lines.append(f"{spk} {utt} - {atk} {key}")
        (data_root / split / f"ASVspoof2019.LA.cm.{split}.txt").write_text("\n".join(proto_lines))

    out_csv = tmp_path / "manifest.csv"
    summary = build_manifest(data_root=data_root, out_path=out_csv, root_dir=tmp_path)
    assert summary["total_rows"] == 4
    assert out_csv.exists()
    assert any("Speaker overlap" in w for w in summary["leakage_warnings"])


def test_voice_detector_missing_model_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(vd, "MODEL_PATH", tmp_path / "missing.pkl")
    monkeypatch.setattr(vd, "META_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(vd, "MANIFEST_PATH", tmp_path / "missing.csv")
    status = vd.get_model_status()
    assert status["trained"] is False
    assert status["manifest_available"] is False
    with pytest.raises(FileNotFoundError):
        vd.load_detector()


def test_voice_detector_train_and_predict_with_mocked_features(monkeypatch, tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "split,path,utterance,speaker,label,attack\n"
        "train,a.wav,U1,S1,real,-\n"
        "train,b.wav,U2,S2,fake,A01\n"
        "train,c.wav,U3,S3,real,-\n"
        "train,d.wav,U4,S4,fake,A01\n"
        "dev,e.wav,U5,S5,real,-\n"
        "dev,f.wav,U6,S6,fake,A02\n"
    )
    monkeypatch.setattr(vd, "ROOT", tmp_path)
    monkeypatch.setattr(vd, "MODEL_PATH", tmp_path / "models" / "voice.pkl")
    monkeypatch.setattr(vd, "META_PATH", tmp_path / "models" / "voice_meta.json")

    def fake_features(path):
        name = str(path)
        if any(tag in name for tag in ("b.wav", "d.wav", "f.wav")):
            return np.ones(84, dtype=np.float32)
        return np.zeros(84, dtype=np.float32)

    monkeypatch.setattr(vd, "extract_audio_features", fake_features)
    res = vd.train_from_manifest(manifest_path=manifest)
    assert res["train_count"] == 4
    assert res["dev_count"] == 2
    assert res["accuracy"] == pytest.approx(1.0)

    pred = vd.predict_file(tmp_path / "f.wav")
    assert pred["label"] == "fake"
    assert pred["fake_probability"] > 0.5
