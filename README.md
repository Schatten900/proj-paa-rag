# Chatbot RAG local

Chatbot baseado em uma LLM executada localmente com Ollama. A arquitetura usa RAG (Retrieval-Augmented Generation): antes de responder, o backend deve recuperar no Qdrant trechos relevantes de um dataset do Hugging Face e enviá-los como contexto para o modelo.

## Visão rápida

<table>
	<tr>
		<td><strong>API Flask</strong><br>Recebe pedidos de ingestão e perguntas; coordena os serviços do backend.</td>
		<td><strong>Ollama</strong><br>Executa localmente a LLM <code>qwen2.5:3b</code> e o modelo de embeddings <code>nomic-embed-text</code>.</td>
	</tr>
	<tr>
		<td><strong>Qdrant</strong><br>Armazena os vetores dos chunks e permite recuperar os mais similares à pergunta.</td>
		<td><strong>Dataset Hugging Face</strong><br>Origem planejada dos documentos; o carregador está preparado como serviço, mas ainda sem implementação.</td>
	</tr>
</table>

## Arquitetura e fluxo

```
flowchart LR
		subgraph Ingestao[Pipeline de ingestão]
				HF[Dataset Hugging Face] --> Loader[DatasetLoaderService]
				Loader --> Markdown[MarkdownService]
				Markdown --> Split[SpliterService]
				Split --> Embed[EmbeddingService]
				Embed --> Ollama[Ollama]
				Embed --> Points[Pontos: vetor + texto + metadados]
				Points --> Repo[QdrantRepository]
				Repo --> Qdrant[(Qdrant)]
		end

		subgraph Chat[Pipeline de pergunta e resposta]
				Client[Cliente HTTP] --> API[Flask: POST /chat]
				API --> ChatService[ChatService]
				ChatService --> RAG[RagService]
				RAG --> QueryEmbed[Embedding da pergunta]
				QueryEmbed --> Ollama
				QueryEmbed --> Search[Busca por similaridade]
				Search --> Qdrant
				Qdrant --> Context[Chunks recuperados]
				Context --> Prompt[PromptBuilderService]
				Prompt --> Generate[LlmService]
				Generate --> Ollama
				Ollama --> Answer[Resposta]
				Answer --> Client
		end
```

### Pipeline de ingestão

1. `DatasetLoaderService.load()` carrega registros do dataset escolhido no Hugging Face.
2. `MarkdownService.convert()` transforma cada registro em conteúdo Markdown. A gravação e leitura de arquivos também podem ser feitas por `save()` e `read()` quando necessário.
3. `SpliterService.create_chunks()` divide o Markdown em trechos menores. O tamanho, a sobreposição e a preservação de metadados devem ser definidos nessa etapa.
4. `EmbeddingService.embed_chunk()` envia cada trecho para o endpoint `/api/embed` do Ollama e obtém seu vetor.
5. A ingestão monta pontos Qdrant com identificador, vetor e payload. O payload deve preservar pelo menos o texto, por exemplo `{"text": "...", "source": "...", "chunk_index": 0}`.
6. `QdrantRepository` cria a coleção e faz `upsert` dos pontos. A coleção configurada é `knowledge_base`, com distância cosseno.

O registro original, o texto convertido, o chunk e seu vetor são conceitos diferentes. O Qdrant deve receber um ponto por chunk, não apenas uma lista de números; o texto e a origem ficam no payload para serem usados na resposta.

Se um modelo de embedding não conseguir gerar um vetor para determinado chunk, os vetores disponíveis ainda são indexados. O chunk só é omitido quando nenhum vetor é gerado; buscas por um vetor nomeado retornam apenas os pontos que contêm esse vetor.

### Pipeline de chat

1. O cliente envia uma pergunta para `POST /chat`.
2. `ChatService` pede ao `RagService` os documentos relacionados.
3. `RagService` gera um embedding para a pergunta e usa `QdrantRepository.search()` para recuperar os pontos mais similares.
4. Os textos dos pontos formam o contexto. `PromptBuilderService` combina esse contexto com a pergunta e as instruções de resposta.
5. `LlmService` envia o prompt ao endpoint `/api/generate` do Ollama e devolve a resposta ao backend.

### Instâncias dos serviços

O `main.py` é o ponto de composição do backend: ele cria uma instância de cada serviço e injeta as dependências. Por exemplo, a mesma instância de `EmbeddingService` é compartilhada pelo splitter e pelo RAG; o mesmo `QdrantRepository` é compartilhado pela ingestão e pela recuperação. Assim, os serviços não criam clientes ou dependências paralelas dentro dos próprios construtores.

## Organização do código

```
backend/
	Dockerfile
	src/
		main.py                         # Aplicação Flask e composição dos serviços
		config/settings.py              # URLs, modelos e coleção via ambiente
		repositories/qdrant_repository.py
		services/
			llm/                          # Chat, construção de prompt e geração
			rag/                          # Embeddings, ingestão e recuperação
			spliter/                      # Loader, Markdown e divisão em chunks
		requirements.txt
ollama/
	Dockerfile
	entrypoint.sh                     # Inicia Ollama e baixa os modelos
docker-compose.yml
README.md
```

## Executar com Docker Compose

### Pré-requisitos

- Docker Engine com o plugin `docker compose`.
- Recursos de memória e CPU suficientes para executar a LLM localmente. A primeira inicialização baixa os modelos e pode demorar.

### Iniciar os serviços

Na raiz do repositório:

```
docker compose up --build
```

O Compose inicia três serviços:

| Serviço | Endereço local | Função |
| --- | --- | --- |
| Backend | `http://localhost:5000` | API Flask |
| Ollama | `http://localhost:11434` | Embeddings e geração de texto |
| Qdrant | `http://localhost:6333` | Banco vetorial HTTP; gRPC em `localhost:6334` |

O backend aguarda os healthchecks do Ollama e do Qdrant. O container do Ollama baixa `qwen2.5:3b` e `nomic-embed-text` quando eles ainda não existem. Os modelos e os dados do Qdrant ficam nos volumes `bot_ollama_data` e `bot_qdrant_data`.

Para encerrar os containers, sem apagar os volumes:

```
docker compose down
```

### Testar a API

Solicitar a ingestão:

```
curl -X POST http://localhost:5000/ingest
```

Enviar uma pergunta:

```
curl -X POST http://localhost:5000/chat \
	-H 'Content-Type: application/json' \
	-d '{"message":"Qual é o assunto dos documentos?"}'
```

Opcionalmente, é possível escolher o vetor e o modo de busca:

```
curl -X POST http://localhost:5000/chat \
	-H 'Content-Type: application/json' \
	-d '{"message":"Qual é o assunto dos documentos?","using":"w2v_avg","exact":false,"hnsw_ef":64,"limit":5}'
```

`using` aceita `sentence` (padrão) ou `w2v_avg`; `exact` seleciona a busca exata por cosseno (padrão: `false`, HNSW aproximada); `hnsw_ef` ajusta a busca HNSW e só pode ser usado com `exact: false`; `limit` define o máximo de resultados (padrão: `3`). Os valores `limit` e `hnsw_ef`, quando informados, devem ser inteiros positivos.

O formato de resposta do chat é:

```
{
	"status": "ok",
	"message": "Resposta gerada pelo modelo",
	"sources": [
		{
			"citation_id": "document-123",
			"document_id": "document-123",
			"point_id": "uuid-do-chunk",
			"source": "org/dataset",
			"url": "https://...",
			"chunk_index": 0,
			"section": "Título da seção",
			"score": 0.91
		}
	]
}
```

O campo `message` é obrigatório. Para uma busca Word2Vec, o modelo precisa ter sido treinado e o índice deve conter o vetor `w2v_avg`; a primeira consulta a uma coleção vazia tenta iniciar a ingestão automaticamente.

`sources` lista os chunks efetivamente usados como contexto, com identificadores do documento e do ponto Qdrant, origem e score. O método `ChatService.chat_with_trace()` também preserva a pergunta, os contextos textuais, a resposta e as fontes. `ChatTrace.to_ragas_record(reference=...)` converte pergunta, contextos e resposta para um registro no formato `user_input`, `retrieved_contexts`, `response` e `reference`, pronto para a etapa de avaliação RAGAS. Esta mudança prepara os dados; a execução do framework e a instalação de RAGAS ficam para o passo de avaliação.

### Comparar os métodos de busca

Crie um arquivo JSONL com consultas rotuladas. Cada linha deve conter uma pergunta e os IDs dos documentos relevantes, usando os valores `document_id` preservados no payload do Qdrant:

```
{"query":"Como as estrelas se formam?","relevant_document_ids":["documento-123","documento-456"]}
```

Os rótulos devem ser revisados pelo grupo; sem eles não é possível medir relevância semântica de forma confiável. Com a coleção indexada, o Word2Vec treinado e os serviços do Compose em execução:

```
docker cp benchmark_queries.jsonl backend-rag:/tmp/benchmark_queries.jsonl
docker compose exec backend python -m src.search_benchmark \
	--queries /tmp/benchmark_queries.jsonl \
	--output /tmp/search_benchmark.json \
	--limit 5 --repeats 10 --hnsw-ef 64
docker cp backend-rag:/tmp/search_benchmark.json ./search_benchmark.json
```

O benchmark compara `sentence` e `w2v_avg`, cada um com busca exata por cosseno e com HNSW. O relatório JSON inclui precisão, recall e MRR por documento, latência mediana e p95 do Qdrant, latência de embedding e recall do HNSW em relação ao resultado exato. Há uma busca de aquecimento antes das repetições; o tempo de embedding é reportado separadamente do tempo da busca. As notas de complexidade também são registradas no relatório.

Para uma comparação justa, use o mesmo conjunto rotulado, a mesma coleção e os mesmos parâmetros em todos os métodos; registre também o hardware e o tamanho do índice. Esse benchmark avalia recuperação, não substitui a avaliação da resposta da LLM por RAGAS ou outro framework.

## Configuração

As variáveis abaixo são definidas no `docker-compose.yml`; os valores padrão do backend estão em `backend/src/config/settings.py`.

| Variável | Padrão | Descrição |
| --- | --- | --- |
| `OLLAMA_URL` | `http://ollama:11434` | Endereço do Ollama na rede do Compose |
| `OLLAMA_LLM_MODEL` | `qwen2.5:3b` | Modelo de geração |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Modelo de embeddings |
| `QDRANT_URL` | `http://qdrant:6333` | Endereço do Qdrant na rede do Compose |
| `QDRANT_COLLECTION` | `knowledge_base` | Nome da coleção vetorial |

As dependências Python estão em `backend/src/requirements.txt`. O projeto usa `datasets` para viabilizar a futura integração com Hugging Face; a divisão dos textos será implementada no próprio projeto, sem uma biblioteca externa de splitter.

## Estado atual e próximos passos

- **Estrutura conectada:** Flask, composição de dependências, chamadas HTTP ao Ollama e acesso ao Qdrant.
- **A implementar:** carregamento do dataset em `DatasetLoaderService.load()`, conversão em `MarkdownService.convert()` e chunking em `SpliterService.create_chunks()`.
- **Persistência a completar:** gerar `PointStruct` por chunk com ID, vetor e payload, e garantir que a coleção seja criada com a dimensão correta antes do `upsert`.
- **Ingestão a validar:** atualmente `read_markdown()` retorna embeddings, mas `QdrantRepository.save()` espera pontos Qdrant; essa transformação precisa ser feita na camada de ingestão.
- **Frontend:** ainda não implementado; a interação disponível está planejada pela API HTTP.
- **Qualidade da resposta:** o prompt pede uma resposta em JSON, mas o formato ainda precisa ser validado e aplicado de forma consistente na chamada ao modelo.
