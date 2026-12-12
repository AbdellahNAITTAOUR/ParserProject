from app.models.hierarchy import (
    DocumentHierarchy,
    DocumentSection,
    SectionContent,
    SectionMetadata,
    section_id_for,
)


def test_section_ids_are_deterministic_and_distinguish_repeated_heading_paths() -> None:
    first_identifier = section_id_for("document-42", 3, ["Requirements", "Materials"])

    assert first_identifier == section_id_for("document-42", 3, ["Requirements", "Materials"])
    assert first_identifier != section_id_for("document-42", 4, ["Requirements", "Materials"])
    assert first_identifier != section_id_for("document-42", 3, ["Requirements", "Tolerances"])


def test_hierarchy_models_serialize_nested_direct_content() -> None:
    parent_id = section_id_for("document-42", 0, ["Requirements"])
    child_id = section_id_for("document-42", 1, ["Requirements", "Materials"])
    hierarchy = DocumentHierarchy(
        document_id="document-42",
        filename="manual.docx",
        title="Technical Manual",
        sections=[
            DocumentSection(
                section_id=parent_id,
                document_id="document-42",
                title="Requirements",
                level=1,
                heading_path=["Requirements"],
                metadata=SectionMetadata(section_index=0, token_count=0),
                children=[
                    DocumentSection(
                        section_id=child_id,
                        document_id="document-42",
                        parent_id=parent_id,
                        title="Materials",
                        level=2,
                        heading_path=["Requirements", "Materials"],
                        content=[SectionContent(content_type="text", text="Use corrosion resistant steel.")],
                        metadata=SectionMetadata(section_index=1, token_count=5),
                    )
                ],
            )
        ],
    )

    serialized = hierarchy.model_dump()

    assert serialized["sections"][0]["content"] == []
    assert serialized["sections"][0]["children"][0]["parent_id"] == parent_id
    assert serialized["sections"][0]["children"][0]["content"][0]["text"] == "Use corrosion resistant steel."
