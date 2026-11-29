

class PromptBuilderService:
    def __init__(self):
        pass

    def build(self, question: str, context: list[str]) -> str:
        context_text = "\n\n".join(context)

        return f"""
        Você é um pesquisador inteligente.

        REGRAS DE RESPOSTA:
        - Responda APENAS o que for perguntado. 
        - NUNCA invente alguma resposta
        - Se o contexto não contiver informação suficiente, diga isso claramente.
        - Utilize linguagem formal e educativa. 
        - EVITE utilização de EMOJIS e utilização de GIRIAS.
        - Caso a pergunta não tenha relação com nenhum documento encontrado, responda educadamente que não pode ajudar.
        - Retorne somente a resposta em linguagem natural, sem JSON e sem metadados.

        PERGUNTA: {question}

        CONTEXTO: {context_text}

        """