from app import format_assistant_message


def test_format_assistant_message_extracts_message_confidence_and_sources():
    formatted = format_assistant_message({
        "answer": '''```json
{"message":"As mitocôndrias produzem energia.","confiance":0.87,"origin":["doc-1"]}
```''',
        "confidence": None,
        "sources": [{
            "document": "dataset",
            "section": "Biologia",
            "retrieval_score": 0.91234,
        }],
    })

    assert formatted.startswith("As mitocôndrias produzem energia.")
    assert '"message"' not in formatted
    assert "**Confiança informada:** 0.87" in formatted
    assert "**Documentos consultados:**" in formatted
    assert "dataset (seção: Biologia) · relevância da busca: 0.91" in formatted


def test_format_assistant_message_keeps_plain_text_answers():
    formatted = format_assistant_message({
        "answer": "Resposta em texto simples.",
        "confidence": 0.5,
        "sources": [],
    })

    assert formatted == "Resposta em texto simples.\n\n---\n**Confiança informada:** 0.5"