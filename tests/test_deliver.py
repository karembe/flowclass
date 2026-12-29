"""Tests of the report tools."""

from flowclass import deliver


def test_missing_measures_are_written_as_not_available():
    assert deliver.number(None) == "n/a"
    assert deliver.number(0.12345) == "0.123"
    assert deliver.spread({"mean": None, "std": None}) == "n/a"


def test_an_empty_row_becomes_a_line_in_the_table():
    text = deliver.table("ll", ["A", "B"], [["1", "2"], [], ["3", "4"]])
    assert text.count(r"\midrule") == 2
    assert r"3 & 4 \\" in text


def test_pages_of_each_section():
    contents = (
        r"\contentsline {section}{\numberline {1}First}{2}{section.1}%" "\n"
        r"\contentsline {subsection}{\numberline {1.1}Part}{3}{subsection.1.1}%" "\n"
        r"\contentsline {section}{\numberline {2}Second}{5}{section.2}%" "\n"
    )
    assert deliver.page_counts(contents, last_page=6) == {"First": 3, "Second": 2}


def test_tables_are_made_from_the_committed_results():
    tables = deliver.make_tables()
    assert set(tables) == {"data", "cv", "test", "settings", "pooled", "scopes", "errors"}
    assert "7,937" in tables["data"]
