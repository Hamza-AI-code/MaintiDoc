from maintidoc.ingestion import chunk_text


def test_chunk_text_returns_non_empty_chunks():
    text = "Le Transformer utilise uniquement l’attention. " * 30
    chunks = chunk_text(text, chunk_size=250, overlap=40)
    assert chunks
    assert all(chunk.strip() for chunk in chunks)
    assert len(chunks) > 1


def test_chunk_text_empty():
    assert chunk_text("   \n ") == []
