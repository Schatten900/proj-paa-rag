"""Interface Gradio para o Chatbot RAG — Projeto PAA.

UI de suporte: consome a API Flask existente via HTTP.
"""

from __future__ import annotations

import json
import os
import re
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
    "Interface de suporte para o chatbot RAG do projeto. "
    "Envie perguntas, ingira documentos e visualize confiança/origem quando disponíveis."
)


class BackendError(RuntimeError):
    """Erro de comunicação com o backend."""


def _extract_json_candidate(text: str) -> str | None:
    """Extrai um possível JSON de uma string (cerca markdown ou objeto solto)."""
    if not text:
        return None

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()

    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped

    # Tenta capturar o primeiro objeto JSON em texto misto.
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        return match.group(0).strip()
    return None


def _normalize_confidence(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return f"{value}%"
    text = str(value).strip()
    return text or None


def parse_assistant_payload(payload: Any) -> dict[str, str | None]:
    """Normaliza a resposta do backend em {message, confiance, origin}.

    Aceita dict, string JSON, JSON dentro de markdown, ou texto puro.
    Nunca levanta exceção para formato inesperado.
    """
    message: str | None = None
    confiance: str | None = None
    origin: str | None = None

    try:
        if isinstance(payload, dict):
            message = payload.get("message") or payload.get("response") or payload.get("text")
            confiance = payload.get("confiance") or payload.get("confidence")
            origin = payload.get("origin") or payload.get("source") or payload.get("origem")
            if message is None:
                message = json.dumps(payload, ensure_ascii=False, indent=2)
        elif isinstance(payload, str):
            candidate = _extract_json_candidate(payload)
            if candidate:
                try:
                    parsed = json.loads(candidate)
                    return parse_assistant_payload(parsed)
                except json.JSONDecodeError:
                    pass
                # Fallback defensivo: alguns LLMs retornam dict-like com aspas simples.
                try:
                    import ast

                    parsed = ast.literal_eval(candidate)
                    if isinstance(parsed, dict):
                        return parse_assistant_payload(parsed)
                except Exception:
                    pass
            message = payload.strip()
        elif payload is None:
            message = ""
        else:
            message = str(payload)
    except Exception:
        message = str(payload)

    message = (message or "").strip()
    origin_text = str(origin).strip() if origin is not None else None
    return {
        "message": message,
        "confiance": _normalize_confidence(confiance),
        "origin": origin_text or None,
    }


def format_assistant_message(payload: Any) -> str:
    parsed = parse_assistant_payload(payload)
    message = parsed["message"] or "(resposta vazia)"
    details: list[str] = []
    if parsed["confiance"]:
        details.append(f"**Confiança:** {parsed['confiance']}")
    if parsed["origin"]:
        details.append(f"**Origem:** {parsed['origin']}")
    if details:
        return message + "\n\n---\n" + "  \n".join(details)
    return message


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
    status = data.get("status", "ok")
    message = data.get("message", "Ingestão concluída.")
    extra = {k: v for k, v in data.items() if k not in {"status", "message"}}
    details = f"\n\nDetalhes: `{json.dumps(extra, ensure_ascii=False)}`" if extra else ""
    return f"✅ **{status}** — {message}{details}"


def chat_with_backend(user_message: str, history: list[dict[str, str]] | None) -> tuple[list[dict[str, str]], str]:
    del history  # O Gradio mantém o estado; não precisamos reenviar histórico ao backend atual.
    clean_message = (user_message or "").strip()
    if not clean_message:
        raise BackendError("Digite uma pergunta antes de enviar.")

    data = _request_json("POST", "/chat", json={"message": clean_message})
    assistant_payload = data.get("message", data)
    assistant_text = format_assistant_message(assistant_payload)
    return assistant_text, "✅ Resposta recebida."


def handle_ingest() -> str:
    try:
        return ingest_documents()
    except Exception as exc:
        return f"❌ {exc}"


def handle_submit(user_message: str, history: list[dict[str, str]] | None):
    history = list(history or [])
    clean_message = (user_message or "").strip()
    if not clean_message:
        return history, "", "⚠️ Digite uma pergunta antes de enviar."

    history.append({"role": "user", "content": clean_message})
    try:
        assistant_text, status = chat_with_backend(clean_message, history)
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

        with gr.Row():
            send_btn = gr.Button("Enviar", variant="primary")
            ingest_btn = gr.Button("Ingerir documentos")
            clear_btn = gr.Button("Limpar conversa")

        status = gr.Markdown("Pronto.")

        submit_inputs = [msg, chatbot]
        submit_outputs = [chatbot, msg, status]

        msg.submit(handle_submit, inputs=submit_inputs, outputs=submit_outputs)
        send_btn.click(handle_submit, inputs=submit_inputs, outputs=submit_outputs)
        ingest_btn.click(handle_ingest, outputs=status)
        clear_btn.click(clear_chat, outputs=[chatbot, msg, status])

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(
        server_name=GRADIO_SERVER_NAME,
        server_port=GRADIO_SERVER_PORT,
        share=GRADIO_SHARE,
    )
