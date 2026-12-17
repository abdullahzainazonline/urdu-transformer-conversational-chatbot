"""Unit tests for Urdu text normalization and tokenization."""

from src.data.normalization import normalize_urdu_text, tokenize_urdu


def test_normalize_alef_and_yeh_variants():
    raw = "آپ أردو إسلامی ى"
    normalized = normalize_urdu_text(raw)
    assert "آ" not in normalized
    assert "أ" not in normalized
    assert "إ" not in normalized
    assert "ى" not in normalized
    assert "اپ اردو اسلامی ی" == normalized


def test_normalize_removes_diacritics_and_extra_spaces():
    raw = "مُحَمَّد   پاکِستان"
    normalized = normalize_urdu_text(raw)
    assert normalized == "محمد پاکستان"


def test_normalize_handles_non_string():
    assert normalize_urdu_text(None) == ""
    assert normalize_urdu_text(123) == ""


def test_tokenize_urdu():
    tokens = tokenize_urdu("آپ کا نام کیا ہے")
    assert tokens == ["آپ", "کا", "نام", "کیا", "ہے"]
    assert tokenize_urdu("") == []
