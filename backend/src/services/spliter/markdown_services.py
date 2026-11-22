from ...model.Document import Document


class MarkdownService:

    def __init__(self):
        pass


    def convert(self,document : Document) -> str:
        # Funcao responsavel por converter para .md o dataset
        markdown = f"""# Documento {document.id}

**Fonte:** {document.source}
**Topico:** {document.metadata.get("topic","Nao informado")}

---

{document.content}

"""

        return markdown
