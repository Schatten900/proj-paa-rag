"""Interface Gradio para o Chatbot RAG — Projeto PAA.

UI de suporte: consome a API Flask existente via HTTP.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import gradio as gr
import requests


BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:5000").rstrip("/")
BACKEND_TIMEOUT = float(os.getenv("BACKEND_TIMEOUT", "300"))
INGEST_TIMEOUT = float(os.getenv("INGEST_TIMEOUT", "43200"))
GRADIO_SERVER_NAME = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
GRADIO_SERVER_PORT = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
GRADIO_SHARE = os.getenv("GRADIO_SHARE", "false").lower() == "true"

APP_TITLE = "Chatbot RAG — Projeto PAA"
APP_DESCRIPTION = (
    "Interface de chat para consultar documentos e selecionar a estratégia de busca."
)
VECTOR_OPTIONS = [
    ("Sentence embeddings", "sentence"),
    ("Word2Vec Average (depende do idioma do corpus)", "w2v_avg"),
]
SEARCH_MODE_OPTIONS = [
    ("HNSW (aproximada)", "hnsw"),
    ("Busca exata por cosseno", "exact"),
]


class BackendError(RuntimeError):
    """Erro de comunicação com o backend."""


def format_assistant_message(data: dict[str, Any]) -> str:
    raw_answer = str(data.get("answer") or "(resposta vazia)").strip()
    answer = raw_answer
    model_confidence = None

    candidate = raw_answer
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        payload = None

    if isinstance(payload, dict) and isinstance(payload.get("message"), str):
        answer = payload["message"].strip() or "(resposta vazia)"
        model_confidence = payload.get("confidence", payload.get("confiance"))

    details = []

    confidence = data.get("confidence")
    if confidence is None:
        confidence = model_confidence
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
            if isinstance(score, (int, float)):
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


def _format_ingestion_result(data: dict[str, Any]) -> str:
    result = data.get("result") or {}
    documents_processed = result.get("documents_processed")
    points_saved = result.get("points_saved")
    details = []
    if documents_processed is not None:
        details.append(f"- Documentos processados: **{documents_processed}**")
    if points_saved is not None:
        details.append(f"- Chunks/embeddings salvos: **{points_saved}**")
    return "✅ **Ingestão concluída.**" + ("\n\n" + "\n".join(details) if details else "")


def _format_ingestion_progress(data: dict[str, Any]) -> str:
    progress = data.get("progress") or {}
    phase = progress.get("phase") or data.get("job") or "preparação"
    details = [f"⏳ **Ingestão em andamento:** {phase}."]
    documents = progress.get("documents_processed") or progress.get("documents")
    if documents is not None:
        details.append(f"Documentos processados: {documents}.")
    points = progress.get("points_saved")
    if points is not None:
        details.append(f"Chunks salvos: {points}.")
    step = progress.get("step")
    if step:
        details.append(f"Etapa: {step}.")
    return " ".join(details)


def chat_with_backend(
    user_message: str,
    history: list[dict[str, str]] | None,
    using: str,
    search_mode: str,
) -> tuple[str, str]:
    del history  # O Gradio mantém o estado; não precisamos reenviar histórico ao backend atual.
    clean_message = (user_message or "").strip()
    if not clean_message:
        raise BackendError("Digite uma pergunta antes de enviar.")

    data = _request_json(
        "POST",
        "/chat",
        json={
            "message": clean_message,
            "using": using,
            "exact": search_mode == "exact",
        },
    )
    assistant_text = format_assistant_message(data)
    return assistant_text, "✅ Resposta recebida."


def handle_ingest():
    yield "⏳ **Preparando a ingestão…** O Word2Vec será treinado se ainda não existir.", gr.Button(interactive=False)

    try:
        started = _request_json("POST", "/ingest")
        if started.get("status") != "started":
            raise BackendError("O backend não iniciou o job de ingestão.")

        deadline = time.monotonic() + INGEST_TIMEOUT
        while time.monotonic() < deadline:
            state = _request_json("GET", "/ingest/status")
            job_status = state.get("status")
            if job_status == "done":
                yield _format_ingestion_result(state), gr.Button(interactive=True)
                return
            if job_status == "error":
                raise BackendError(state.get("error") or "Falha desconhecida na ingestão.")

            yield _format_ingestion_progress(state), gr.Button(interactive=False)
            time.sleep(2)

        raise BackendError(
            f"A ingestão excedeu o limite de espera de {INGEST_TIMEOUT:g} segundos. "
            "Confira o estado em /ingest/status."
        )
    except Exception as exc:
        yield f"❌ **Falha na ingestão:** {exc}", gr.Button(interactive=True)


def handle_submit(
    user_message: str,
    history: list[dict[str, str]] | None,
    using: str,
    search_mode: str,
):
    history = list(history or [])
    clean_message = (user_message or "").strip()
    if not clean_message:
        return history, "", "⚠️ Digite uma pergunta antes de enviar."

    history.append({"role": "user", "content": clean_message})
    try:
        assistant_text, status = chat_with_backend(
            clean_message, history, using, search_mode
        )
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
        using = gr.Dropdown(
            choices=VECTOR_OPTIONS,
            value="sentence",
            label="Representação vetorial",
        )
        search_mode = gr.Dropdown(
            choices=SEARCH_MODE_OPTIONS,
            value="hnsw",
            label="Método de busca",
        )

        with gr.Row():
            send_btn = gr.Button("Enviar", variant="primary")
            ingest_btn = gr.Button("Ingerir documentos")
            clear_btn = gr.Button("Limpar conversa")

        status = gr.Markdown("Pronto.")

        submit_inputs = [msg, chatbot, using, search_mode]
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
