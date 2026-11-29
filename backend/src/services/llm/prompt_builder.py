

class PromptBuilderService:
    def __init__(self):
        pass

    def build(self, question: str, context: list[str]) -> str:
        context_text = "\n\n".join(context)

        return f"""
        Você é um pesquisador inteligente.

        REGRAS DE RESPOSTA:
        - Responda somente com informações sustentadas pelo contexto; não invente fatos.
        - Responda em português formal e educativo, sem emojis ou gírias.
        - Cite afirmações factuais no texto usando [document_id=ID], com um ID presente no contexto.
        - Se o contexto não permitir responder, diga isso em message, use confidence abaixo de 75 e origin vazio.
        - Retorne somente um objeto JSON com as chaves message (string), confidence (número de 0 a 100)
          e origin (lista ordenada, sem repetições, dos IDs citados na mensagem).
        - Não inclua Markdown, comentários nem chaves adicionais.

        PERGUNTA: {question}

        CONTEXTO: {context_text}

        """