from ...model.Document import Document


class MarkdownService:

    def __init__(self):
        pass

    def convert(self, document: Document) -> str:
        
        body = document.content.strip()
        title = str(document.metadata.get("title") or "").strip()
        return f"# {title}\n\n{body}" if title else body