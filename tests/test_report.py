"""Tests of the report tools."""

from flowclass import report


def test_missing_measures_are_written_as_not_available():
    assert report.number(None) == "n/a"
    assert report.number(0.12345) == "0.123"
    assert report.spread({"mean": None, "std": None}) == "n/a"


def test_an_empty_row_becomes_a_line_in_the_table():
    text = report.table("ll", ["A", "B"], [["1", "2"], [], ["3", "4"]])
    assert text.count(r"\midrule") == 2
    assert r"3 & 4 \\" in text


def test_tables_are_made_from_the_committed_results():
    tables = report.make_tables()
    assert set(tables) == {"data", "cv", "test", "settings", "pooled", "scopes", "errors"}
    assert "7,937" in tables["data"]
