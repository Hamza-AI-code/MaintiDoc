from maintidoc.pdf_ingestion import make_document_id, safe_filename, _table_to_text


def test_document_id_is_stable():
    payload = b"maintidoc-test"
    assert make_document_id(payload) == make_document_id(payload)
    assert len(make_document_id(payload)) == 20


def test_safe_filename_removes_path_and_unsafe_characters():
    assert safe_filename("../../manual technique?.pdf") == "manual_technique_.pdf"


def test_table_to_text_keeps_cells():
    assert _table_to_text([["Nom", "Valeur"], ["Temp", "20"]]) == "Nom | Valeur\nTemp | 20"
