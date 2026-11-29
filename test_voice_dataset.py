from scripts.prepare_voice_dataset import parse_protocol_line


def test_protocol_bonafide_line():
    parsed = parse_protocol_line("speaker1 LA_T_0001 - - bonafide")
    assert parsed == ("LA_T_0001", "real", "-")


def test_protocol_spoof_line():
    parsed = parse_protocol_line("speaker1 LA_T_0002 - A01 spoof")
    assert parsed == ("LA_T_0002", "fake", "A01")


def test_protocol_rejects_unlabeled_line():
    assert parse_protocol_line("speaker1 LA_E_0003 - - -") is None
