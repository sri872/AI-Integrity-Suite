from app.modules.voxdetect import context_risk, combine_available_signals


def test_context_score_is_bounded():
    assert context_risk(True, True, True, True) == 100
    assert context_risk() == 0


def test_missing_model_signals_do_not_fake_overall_score():
    result = combine_available_signals(deepfake_score=None, prosody_score=20,
                                      voiceprint_score=None, context_score=50)
    assert result["score"] is None
    assert result["classification"] == "INCOMPLETE ANALYSIS"
    assert set(result["missing_signals"]) == {"deepfake", "voiceprint"}


def test_weighted_score_when_all_signals_present():
    result = combine_available_signals(20, 40, 60, 80)
    assert result["score"] == 37.0
    assert result["classification"] == "MEDIUM"
