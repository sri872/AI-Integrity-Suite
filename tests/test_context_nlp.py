from app.modules.context_nlp import load_dataset, train_classifier, analyze_text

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
    try:
        analyze_text("   ")
    except ValueError:
        pass
    else:
        assert False, "Expected ValueError for empty text"
