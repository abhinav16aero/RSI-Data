from rsi_service.normalization import extract_first_number, extract_period, parse_number


def test_parse_number_indian_format() -> None:
    assert parse_number("1,23,456") == 123456.0
    assert parse_number("(12,340.5)") == -12340.5
    assert parse_number("(-)4.70") == -4.7
    assert parse_number("−9.4") == -9.4


def test_extract_number_and_unit() -> None:
    parsed = extract_first_number("Gross earnings Rs. 1,234 crore")
    assert parsed.value == 1234.0
    assert parsed.unit == "INR"


def test_extract_period() -> None:
    assert extract_period("Passenger traffic during 2023-24") == "2023-24"
    assert extract_period("data for FY 2019") == "2019"
