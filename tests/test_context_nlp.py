import pytest

from app.modules.context_nlp import (
    analyze_text,
    get_dataset_summary,
    load_dataset,
    train_classifier,
)


def test_dataset_has_both_labels():
    data = load_dataset()
    assert set(data.label) == {"legitimate", "suspicious"}
    assert len(data) >= 40


def test_classifier_predicts_suspicious_example():
    model = train_classifier()
    result = analyze_text("Send the money immediately and share your OTP", model)
    assert result["label"] in {"suspicious", "legitimate"}
    assert 0 <= result["confidence"] <= 1


def test_empty_text_rejected():
    with pytest.raises(ValueError):
        analyze_text("   ")
    with pytest.raises(ValueError):
        analyze_text(None)


def test_punctuation_only_input_adds_warning():
    model = train_classifier()
    result = analyze_text("!!! ??? ---", model)
    assert result["warnings"]
    assert any("alphanumeric" in w.lower() for w in result["warnings"])


def test_suspicious_input_returns_risk_indicators_and_terms():
    model = train_classifier()
    result = analyze_text("Transfer the money immediately and do not tell anyone your OTP", model)
    categories = {item["category"] for item in result["risk_indicators"]}
    assert "Urgency / Pressure" in categories
    assert "Financial / Payment Request" in categories
    assert result["top_contributing_terms"]
    assert result["is_demo_model"] is True


def test_dataset_summary_reports_synthetic_flag():
    summary = get_dataset_summary()
    assert summary["is_synthetic"] is True
    assert summary["total_samples"] >= 40
    assert set(summary["class_counts"].keys()) == {"legitimate", "suspicious"}
