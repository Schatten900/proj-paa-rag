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
		<td><strong>Dataset Hugging Face</strong><br>Origem configurável dos documentos, lidos em streaming com limites por quantidade e bytes.</td>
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
3. `SpliterService.create_chunks()` divide o Markdown em chunks de até 1.000 caracteres, com sobreposição configurada de 100 caracteres e metadados de origem/seção.
4. `SpliterService.read_markdown()` gera os vetores nomeados `sentence` (Ollama, lotes de 32 chunks) e `w2v_avg` (média dos vetores Word2Vec).
5. A ingestão monta um ponto Qdrant por chunk, com ID determinístico, vetores disponíveis e payload contendo texto e metadados.
6. `QdrantRepository` cria a coleção e faz `upsert` em lotes; a busca usa cosseno exato ou HNSW.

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

O Compose inicia a interface e os serviços de backend:

| Serviço | Endereço local | Função |
| --- | --- | --- |
| Frontend | `http://localhost:7860` | Interface Gradio do chatbot |
| Backend | `http://localhost:5000` | API Flask |
| Ollama | `http://localhost:11435` | Embeddings e geração de texto |
| Qdrant | `http://localhost:6333` | Banco vetorial HTTP; gRPC em `localhost:6334` |

A interface acessa o backend pela rede interna do Compose (`http://backend:5000`).

O backend aguarda os healthchecks do Ollama e do Qdrant. O container do Ollama baixa `qwen2.5:3b` e `nomic-embed-text` quando eles ainda não existem. Os modelos e os dados do Qdrant ficam nos volumes `bot_ollama_data` e `bot_qdrant_data`.

### Execução local com o corpus Carolina/jud e Ollama nativo (GPU)

Este é o fluxo usado para treinar o `jud` do Corpus Carolina. O Ollama roda
nativo no Windows (Vulkan/GPU) e o backend consome um corpus já extraído em
`data/carolina_jud/documents.jsonl`, sem o script `datasets` do Carolina.

#### 1. Baixar e extrair o corpus (host)

```
hf download carolina-c4ai/corpus-carolina --repo-type dataset \
  --include "corpus/judicial_branch/*" --local-dir data/corpus-carolina
python scripts/carolina_jud_corpus.py
```

O `jud` completo tem 38.187 documentos e **734.647.185 bytes de texto
(0,684 GiB)**; o card do Carolina informa ~1 GB para a taxonomia, mas esse valor
inclui o XML bruto. Use `bytes_loaded`/`bytes_indexed` no relatório.

#### 2. Treinar o Word2Vec (host)

```
python -m venv .venv
.venv\Scripts\pip install gensim==4.4.0
.venv\Scripts\python scripts/train_carolina_w2v.py
```

O treino salva `data/carolina_jud/w2v_jud.kv` e o arquivo
`w2v_jud.kv.vectors.npy` ao final de cada época. No i5-11400F, as 5 épocas
levaram ~575 s, com vocabulário de 97.231 palavras e 300 dimensões.

#### 3. Subir backend + Qdrant

```
docker compose -f docker-compose.yml -f docker-compose.local.yml up -d --build qdrant backend
docker compose -f docker-compose.yml -f docker-compose.local.yml ps
curl -s http://localhost:5000/dataset/inspect | python -m json.tool
```

O override local monta `./data` em `/app/data`, usa `LOCAL_CORPUS_PATH`,
`W2V_MODEL_PATH` e aponta `OLLAMA_URL` para o Ollama nativo do host
(`http://host.docker.internal:11434`).

#### 4. Indexar e testar o chat

Como o Word2Vec já foi treinado no host, não é necessário chamar
`POST /ingest/w2v`. Inicie a indexação e acompanhe o status:

```
curl -i -X POST http://localhost:5000/ingest/index
curl -s http://localhost:5000/ingest/status | python -m json.tool
```

Quando o status indicar `"done"`, teste uma pergunta e confira `sources`:

```
curl -X POST http://localhost:5000/chat \
	-H 'Content-Type: application/json' \
	-d '{"message":"O que é um agravo interno?","using":"sentence"}'
```

Para encerrar sem apagar os dados persistidos:

```
docker compose -f docker-compose.yml -f docker-compose.local.yml down
```

Não acrescente `-v` ao `down`, pois isso apagaria os volumes. Para a
configuração ampla de avaliação, use o perfil descrito em “Preparar o corpus”.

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

`sources` lista os chunks efetivamente usados como contexto, com identificadores do documento e do ponto Qdrant, origem e score. `ChatService.chat_with_trace()` preserva pergunta, contextos, resposta e fontes; `ChatTrace.to_ragas_record(reference=...)` converte o rastro para o formato de entrada do RAGAS.

### Comparar os métodos de busca

#### Preparar o corpus

> **Fluxo legado via Hugging Face.** Para o Carolina/jud, use a seção
> “Execução local com o corpus Carolina/jud e Ollama nativo (GPU)” acima. O
> caminho abaixo é mantido para a configuração de avaliação ampla de 10 GB.

O Compose padrão limita a ingestão a 5 documentos e 5 MiB. Para uma execução de avaliação alinhada ao requisito de 10 GB, use o override opcional, que remove o limite de documentos, configura um teto de 10 GB decimais e separa o índice em `knowledge_base_eval`. Isso não inicia o download ou a ingestão por si só:

```
docker compose -f docker-compose.yml -f docker-compose.eval.yml up -d --build
```

Treine o Word2Vec e aguarde o job concluir antes de indexar:

```
curl -X POST http://localhost:5000/ingest/w2v
curl http://localhost:5000/ingest/status
curl -X POST http://localhost:5000/ingest/index
curl http://localhost:5000/ingest/status
```

O resultado do treinamento informa `bytes_loaded`; o da indexação, `bytes_indexed`. São bytes do texto original processado, não do armazenamento final do Qdrant. Confira esses valores antes de afirmar que o corpus atingiu 10 GB. O limite é configurável por `HF_MAX_BYTES` e `HF_MAX_DOCUMENTS`. Treine e indexe com os mesmos limites. O processamento de 10 GB pode levar bastante tempo e requer espaço de armazenamento e memória adequados.

#### Preparar consultas rotuladas

Há oito perguntas candidatas em [evaluation_queries.template.jsonl](./backend/src/evaluation_queries.template.jsonl), cobrindo astronomia, biologia, clima e química. São apenas sementes: substitua ou remova qualquer pergunta que não possa ser respondida a partir do corpus efetivamente indexado.

Copie o template e preencha, manualmente, `relevant_document_ids` com IDs existentes no payload do Qdrant e `reference` com uma resposta curta sustentada por esses documentos:

```
cp backend/src/evaluation_queries.template.jsonl backend/src/evaluation_queries.jsonl
```

Cada linha deve conter pergunta e documentos relevantes:

```
{"case_id":"sci-01","category":"astronomia","query":"O que diferencia uma estrela de um planeta?","relevant_document_ids":["ID_REAL_DO_QDRANT"],"reference":"Resposta breve baseada no documento rotulado."}
```

Os IDs e referências não são preenchidos automaticamente: os rótulos devem ser conferidos pelo grupo. O benchmark rejeita linhas sem `relevant_document_ids`; não use IDs fictícios. O avaliador RAGAS também exige `reference` não vazia para cada caso que será avaliado.

#### Executar o benchmark de recuperação

Com o índice completo, copie o conjunto rotulado para o container e rode:

```
docker cp backend/src/evaluation_queries.jsonl backend-rag:/tmp/benchmark_queries.jsonl
docker compose exec backend python -m src.search_benchmark \
	--queries /tmp/benchmark_queries.jsonl \
	--output /tmp/search_benchmark.json \
	--limit 5 --repeats 10 --hnsw-ef 64
docker cp backend-rag:/tmp/search_benchmark.json ./search_benchmark.json
```

O benchmark compara `sentence` e `w2v_avg`, cada um com busca exata por cosseno e com HNSW. O relatório JSON inclui precisão, recall e MRR por documento, latência mediana e p95 do Qdrant, latência de embedding e recall do HNSW em relação ao resultado exato. Há uma busca de aquecimento antes das repetições; o tempo de embedding é reportado separadamente do tempo da busca. As notas de complexidade também são registradas no relatório.

Para uma comparação justa, use a mesma coleção/snapshot e os mesmos rótulos nos quatro modos; registre também o hardware e o tamanho do índice. Se avaliar limites de ingestão diferentes, use uma coleção separada por tamanho para não misturar os pontos persistidos. Esse benchmark avalia recuperação, não substitui a avaliação da resposta da LLM por RAGAS.

#### Avaliar respostas com RAGAS

O avaliador executa geração e julgamento no Ollama local, sem enviar perguntas, contextos ou respostas a um provedor externo; o tracking do RAGAS também é desativado. Por padrão, usa os seis primeiros casos do JSONL, busca os cinco melhores chunks com `sentence`/HNSW e calcula `context_recall`, `faithfulness` e `factual_correctness`. Registra também latência end-to-end por caso e média (recuperação + geração). O limite reduz o tempo de execução; ajuste `--max-cases` ou selecione/reordene casos no arquivo conforme necessário.

```
docker compose exec backend python -m src.ragas_evaluation \
	--queries /app/src/evaluation_queries.jsonl \
	--output /tmp/ragas_evaluation.json \
	--using sentence --limit 5 --hnsw-ef 64 --max-cases 6
docker cp backend-rag:/tmp/ragas_evaluation.json ./ragas_evaluation.json
```

Para avaliar outro vetor, use `--using w2v_avg` (após treinar o modelo); para busca exata, acrescente `--exact`. Cada execução grava parâmetros, modelo, casos, respostas, contextos, fontes, notas por caso e médias em JSON. Para comparar configurações, execute uma vez por configuração e preserve os relatórios separados. O modelo de julgamento é `RAGAS_EVALUATOR_MODEL`, cujo padrão é o mesmo modelo Ollama usado para geração; essa reutilização pode enviesar as notas, que devem ser interpretadas como estimativas e conferidas junto às referências.

## Configuração

As variáveis abaixo são definidas no `docker-compose.yml`; os valores padrão do backend estão em `backend/src/config/settings.py`.

| Variável | Padrão | Descrição |
| --- | --- | --- |
| `OLLAMA_URL` | `http://ollama:11434` | Endereço do Ollama na rede do Compose |
| `OLLAMA_LLM_MODEL` | `qwen2.5:3b` | Modelo de geração |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Modelo de embeddings |
| `RAGAS_EVALUATOR_MODEL` | valor de `OLLAMA_LLM_MODEL` | Modelo local usado pelo RAGAS como avaliador |
| `QDRANT_URL` | `http://qdrant:6333` | Endereço do Qdrant na rede do Compose |
| `QDRANT_COLLECTION` | `knowledge_base` | Nome da coleção vetorial |
| `LOCAL_CORPUS_PATH` | vazio | JSONL local do corpus; quando definido, tem precedência sobre o Hugging Face |
| `LOCAL_CORPUS_SOURCE` | `<dataset>:<taxonomia>` | Rótulo de origem gravado no payload |
| `EMBED_BATCH_SIZE` | `256` | Chunks por requisição de embedding (validado na GPU) |
| `W2V_MODEL_PATH` | `/app/models/w2v_local.kv` | `KeyedVectors`; no Compose local aponta para `data/carolina_jud/w2v_jud.kv` |

As dependências Python estão em `backend/src/requirements.txt`; RAGAS está fixado em `0.4.4`. O Compose local usa a coleção `knowledge_base_jud` para não misturar com índices anteriores.

## Estado da implementação

- **Busca e ingestão:** os serviços de dataset, conversão/chunking, embeddings nomeados, persistência Qdrant e escolha de busca estão conectados. Há dois modos de corpus: Hugging Face e JSONL local (`LOCAL_CORPUS_PATH`).
- **Avaliação:** há benchmark de recuperação para os quatro modos e avaliador RAGAS configurável, com relatórios JSON.
- **Carolina/jud:** corpus extraído (38.187 documentos, 0,684 GiB de texto), Word2Vec treinado (97.231 palavras) e índice concluído com **855.881 pontos** na coleção `knowledge_base_jud`; chat validado com as buscas `sentence` e `w2v_avg`.
- **Pendências do grupo:** decidir se o requisito é 1 GB de texto (o `jud` rende 0,684 GiB) ou o 1 GB do card; revisar as perguntas candidatas para o domínio jurídico; executar e guardar benchmark/RAGAS em hardware registrado.
- **Frontend:** implementado em Gradio (`frontend/app.py`), com chat, seleção de vetor/busca e botão de ingestão.
