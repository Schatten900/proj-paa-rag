# Frontend — Chatbot RAG (Projeto PAA)

Interface web simples em **Gradio** para demonstração do chatbot RAG do projeto. A UI é apenas suporte: ela não implementa RAG/LLM, apenas consome a API Flask existente.

## Objetivo

Fornecer uma tela de chat para:

- enviar perguntas ao endpoint `POST /chat`;
- acionar a ingestão de documentos pelo endpoint `POST /ingest`;
- visualizar a resposta do assistente com **confiança** e **origem** quando o backend retornar esses campos;
- limpar o histórico da conversa na sessão.

## Arquitetura de integração

```text
Usuário -> Gradio (frontend/app.py) -> HTTP -> Flask backend (/chat, /ingest) -> RAG/Ollama/Qdrant
```

A UI chama o backend pelo lado do servidor Python usando `requests`, então não é necessário configurar CORS no Flask para este cenário.

## Pré-requisitos

- Python 3.10+ (recomendado 3.11/3.12).
- Backend do projeto rodando e acessível.
- Dependências Python do frontend: `gradio` e `requests`.

## Configuração

Variáveis de ambiente opcionais:

| Variável | Padrão | Descrição |
|---|---|---|
| `BACKEND_URL` | `http://localhost:5000` | URL base da API Flask |
| `BACKEND_TIMEOUT` | `300` | Timeout das requisições em segundos |
| `GRADIO_SERVER_NAME` | `127.0.0.1` | Host de bind do Gradio |
| `GRADIO_SERVER_PORT` | `7860` | Porta do Gradio |
| `GRADIO_SHARE` | `false` | Define `true` para criar link público do Gradio |

## Execução local

Na raiz do repositório (ou dentro de `frontend/`), instale as dependências:

```bash
cd frontend
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS/Git Bash
# source .venv/bin/activate

pip install -r requirements.txt
```

Inicie a interface:

```bash
python app.py
```

Por padrão, a UI ficará disponível em `http://127.0.0.1:7860`.

## Uso

1. **Inicie o backend** (ex.: via Docker Compose na raiz do projeto):
   ```bash
   docker compose up --build
   ```
2. **Abra a UI** do Gradio.
3. Clique em **Ingerir documentos** para popular/atualizar a base vetorial antes da primeira pergunta, se necessário.
4. Digite a pergunta no campo de chat e envie.
5. Use **Limpar conversa** para reiniciar o histórico da sessão.

## Contrato esperado do backend

### `POST /chat`

Request:

```json
{
  "message": "Qual é o assunto dos documentos?"
}
```

Response esperada:

```json
{
  "status": "ok",
  "message": "..."
}
```

O campo `message` pode conter texto puro ou um JSON em string com campos como:

```json
{
  "message": "Resposta...",
  "confiance": "85%",
  "origin": "documento.txt"
}
```

A UI faz parse defensivo: se o formato vier diferente, exibe o conteúdo bruto sem quebrar.

### `POST /ingest`

A UI chama este endpoint ao clicar em **Ingerir documentos** e mostra o resultado retornado pelo backend.

## Limitações

- A UI depende do backend já estar rodando e corretamente configurado.
- A qualidade e o formato da resposta dependem do LLM/prompt configurado no backend.
- O tempo de resposta pode ser alto em execução local com Ollama.
- O histórico é apenas da sessão atual do navegador/app; não há persistência.
- Não há streaming de tokens; a resposta aparece após a conclusão da chamada.

## Execução com Docker (opcional)

O `Dockerfile` foi preparado para execução isolada do frontend. Exemplo:

```bash
docker build -t rag-frontend ./frontend
docker run --rm -p 7860:7860 -e BACKEND_URL=http://host.docker.internal:5000 rag-frontend
```

> Em Linux, pode ser necessário ajustar `BACKEND_URL` para o endereço acessível do backend a partir do container.
