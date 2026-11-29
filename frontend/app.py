"""Interface Gradio para o Chatbot RAG — Projeto PAA.

UI de suporte: consome a API Flask existente via HTTP.
"""

from __future__ import annotations

import json
import os
from typing import Any

import gradio as gr
import requests


BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:5000").rstrip("/")
BACKEND_TIMEOUT = float(os.getenv("BACKEND_TIMEOUT", "300"))
GRADIO_SERVER_NAME = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
GRADIO_SERVER_PORT = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
GRADIO_SHARE = os.getenv("GRADIO_SHARE", "false").lower() == "true"

APP_TITLE = "Chatbot RAG — Projeto PAA"
APP_DESCRIPTION = (
    "Interface de chat para consultar documentos e selecionar a estratégia de busca."
)
SEARCH_TYPES = [
    ("Similaridade de cosseno", "cosine_similarity"),
    ("Word2Vec Average", "word2vec_average"),
    ("Sentence Embeddings", "sentence_embeddings"),
    ("HNSW Search", "hnsw_search"),
]


class BackendError(RuntimeError):
    """Erro de comunicação com o backend."""


def format_assistant_message(data: dict[str, Any]) -> str:
    answer = str(data.get("answer") or "(resposta vazia)").strip()
    details = []

    confidence = data.get("confidence")
    if confidence is not None:
        details.append(f"**Confiança informada:** {confidence}")

    sources = data.get("sources") or []
    if sources:
        details.append("**Documentos consultados:**")
        for source in sources:
            document = source.get("document") or "Documento sem identificação"
            section = source.get("section")
            citation = f"- {document}"
            if section:
                citation += f" (seção: {section})"
            score = source.get("retrieval_score")
            if score is not None:
                citation += f" · relevância da busca: {score:.2f}"
            details.append(citation)

    return answer + ("\n\n---\n" + "\n".join(details) if details else "")


def _request_json(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    url = f"{BACKEND_URL}{path}"
    try:
        response = requests.request(method, url, timeout=BACKEND_TIMEOUT, **kwargs)
    except requests.exceptions.Timeout as exc:
        raise BackendError(
            f"Tempo esgotado ao chamar {path} ({BACKEND_TIMEOUT}s). Verifique se o backend/Ollama está respondendo."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise BackendError(
            f"Não foi possível conectar ao backend em {BACKEND_URL}. Confirme se o Flask está rodando."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise BackendError(f"Falha na requisição para {path}: {exc}") from exc

    if response.status_code >= 400:
        detail = response.text.strip()
        try:
            data = response.json()
            detail = data.get("error") or data.get("message") or json.dumps(data, ensure_ascii=False)
        except ValueError:
            pass
        raise BackendError(f"Erro HTTP {response.status_code} em {path}: {detail}")

    try:
        data = response.json()
    except ValueError as exc:
        raise BackendError(f"Resposta inválida do backend em {path}: não é JSON.") from exc

    if not isinstance(data, dict):
        raise BackendError(f"Resposta inesperada do backend em {path}: esperado objeto JSON.")
    return data


def ingest_documents() -> str:
    data = _request_json("POST", "/ingest")
    message = data.get("message", "Ingestão concluída.")

    documents_processed = data.get("documents_processed")
    points_saved = data.get("points_saved")
    details = []
    if documents_processed is not None:
        details.append(f"- Documentos processados: **{documents_processed}**")
    if points_saved is not None:
        details.append(f"- Chunks/embeddings salvos: **{points_saved}**")

    extra = {
        k: v
        for k, v in data.items()
        if k not in {"status", "message", "documents_processed", "points_saved"}
    }
    if extra:
        details.append(f"- Detalhes adicionais: `{json.dumps(extra, ensure_ascii=False)}`")

    details_text = "\n".join(details)
    return f"✅ **Ingestão concluída** — {message}" + (
        f"\n\n{details_text}" if details_text else ""
    )


def chat_with_backend(
    user_message: str,
    history: list[dict[str, str]] | None,
    search_type: str,
) -> tuple[str, str]:
    del history  # O Gradio mantém o estado; não precisamos reenviar histórico ao backend atual.
    clean_message = (user_message or "").strip()
    if not clean_message:
        raise BackendError("Digite uma pergunta antes de enviar.")

    data = _request_json(
        "POST",
        "/chat",
        json={"message": clean_message, "search_type": search_type},
    )
    assistant_text = format_assistant_message(data)
    return assistant_text, "✅ Resposta recebida."


def handle_ingest():
    yield "⏳ **Ingerindo documentos…** Isso pode levar alguns minutos.", gr.Button(interactive=False)

    try:
        result = ingest_documents()
        yield result, gr.Button(interactive=True)
    except Exception as exc:
        yield f"❌ **Falha na ingestão:** {exc}", gr.Button(interactive=True)


def handle_submit(user_message: str, history: list[dict[str, str]] | None, search_type: str):
    history = list(history or [])
    clean_message = (user_message or "").strip()
    if not clean_message:
        return history, "", "⚠️ Digite uma pergunta antes de enviar."

    history.append({"role": "user", "content": clean_message})
    try:
        assistant_text, status = chat_with_backend(clean_message, history, search_type)
        history.append({"role": "assistant", "content": assistant_text})
        return history, "", status
    except Exception as exc:
        history.append({"role": "assistant", "content": f"❌ {exc}"})
        return history, "", f"❌ {exc}"


def clear_chat():
    return [], "", "Conversa limpa."


def build_demo() -> gr.Blocks:
    with gr.Blocks(title=APP_TITLE) as demo:
        gr.Markdown(f"# {APP_TITLE}")
        gr.Markdown(APP_DESCRIPTION)
        gr.Markdown(f"**Backend configurado:** `{BACKEND_URL}`")

        chatbot = gr.Chatbot(
            label="Conversa",
            height=460,
            type="messages",
        )
        msg = gr.Textbox(
            label="Sua pergunta",
            placeholder="Digite sua pergunta. Enter envia, Shift+Enter quebra linha",
            lines=1,
            max_lines=6,
            autofocus=True,
        )
        search_type = gr.Dropdown(
            choices=SEARCH_TYPES,
            value="cosine_similarity",
            label="Tipo de busca",
        )

        with gr.Row():
            send_btn = gr.Button("Enviar", variant="primary")
            ingest_btn = gr.Button("Ingerir documentos")
            clear_btn = gr.Button("Limpar conversa")

        status = gr.Markdown("Pronto.")

        submit_inputs = [msg, chatbot, search_type]
        submit_outputs = [chatbot, msg, status]

        msg.submit(handle_submit, inputs=submit_inputs, outputs=submit_outputs)
        send_btn.click(handle_submit, inputs=submit_inputs, outputs=submit_outputs)
        ingest_btn.click(handle_ingest, outputs=[status, ingest_btn])
        clear_btn.click(clear_chat, outputs=[chatbot, msg, status])

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(
        server_name=GRADIO_SERVER_NAME,
        server_port=GRADIO_SERVER_PORT,
        share=GRADIO_SHARE,
    )
