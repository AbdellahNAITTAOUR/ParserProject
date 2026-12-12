import pytest

from app.models.hierarchy import SectionType
from app.services.section_classifier import SectionClassifier, normalize_heading_title


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        (" Contents. ", "contents"),
        ("TABLE   OF CONTENTS:", "table of contents"),
        ("Inhaltsverzeichnis", "inhaltsverzeichnis"),
        ("INHALTSÜBERSICHT", "inhaltsübersicht"),
        ("Sommaire", "sommaire"),
        ("Table des matie\u0300res", "table des matières"),
    ],
)
def test_normalize_heading_title_handles_supported_table_of_contents_forms(title: str, expected: str) -> None:
    assert normalize_heading_title(title) == expected


@pytest.mark.parametrize("title", ["Table 10 - Minimum width of strip footings", "Contents of concrete", "Inhalt"])
def test_classifier_does_not_match_partial_or_technical_titles(title: str) -> None:
    assert SectionClassifier().classify(title) == (SectionType.CONTENT, True)


def test_classifier_inherits_non_searchable_type_from_table_of_contents_parent() -> None:
    assert SectionClassifier().classify("Section 1", SectionType.TABLE_OF_CONTENTS) == (
        SectionType.TABLE_OF_CONTENTS,
        False,
    )
