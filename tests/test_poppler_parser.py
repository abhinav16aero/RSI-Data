from rsi_service.extract.poppler_parser import _sanitize_xml_text


def test_sanitize_xml_text_replaces_invalid_control_chars() -> None:
    raw = "<doc><word>abc\x07def</word></doc>"
    cleaned = _sanitize_xml_text(raw)
    assert "\x07" not in cleaned
    assert "<word>abc def</word>" in cleaned

