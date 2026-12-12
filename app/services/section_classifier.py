import re
import unicodedata

from app.models.hierarchy import SectionType

TABLE_OF_CONTENTS_HEADINGS = frozenset(
    {
        "contents",
        "table of contents",
        "inhaltsverzeichnis",
        "inhaltsübersicht",
        "sommaire",
        "table des matières",
    }
)


def normalize_heading_title(title: str) -> str:
    """Normalize a heading for exact deterministic section classification."""
    normalized = unicodedata.normalize("NFKC", title).strip().casefold()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.rstrip(" .,:;!?…")


class SectionClassifier:
    """Classify headings by their normalized title."""

    def classify(self, title: str, parent_type: SectionType | None = None) -> tuple[SectionType, bool]:
        """Return inherited TOC classification or the exact heading classification."""
        if parent_type is SectionType.TABLE_OF_CONTENTS:
            return SectionType.TABLE_OF_CONTENTS, False
        if normalize_heading_title(title) in TABLE_OF_CONTENTS_HEADINGS:
            return SectionType.TABLE_OF_CONTENTS, False
        return SectionType.CONTENT, True
