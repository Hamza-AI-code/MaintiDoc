from maintidoc.models import Answer, Citation, IngestResponse, QueryRequest


def test_query_request_validation():
    request = QueryRequest(question="Quel est le principe du Transformer ?")
    assert request.top_k == 5
    assert request.modality == "all"


def test_answer_schema():
    answer = Answer(
        answer="Une réponse source.",
        citations=[
            Citation(
                document="attention.pdf",
                page=3,
                content_type="text",
                excerpt="Scaled dot-product attention.",
            )
        ],
    )
    assert answer.citations[0].page == 3


def test_ingest_response_schema():
    response = IngestResponse(
        document_id="abc",
        filename="attention.pdf",
        text_chunks=10,
        table_chunks=2,
        image_chunks=3,
    )
    assert response.text_chunks == 10
