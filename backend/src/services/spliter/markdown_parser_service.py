
from markdown_it import MarkdownIt


class MarkdownParserService:

    def __init__(self):
        # O preset default oferece suporte a tabelas.
        self.parser = MarkdownIt("default")

    def parse(self, markdown: str) -> list[dict]:

        lines = markdown.splitlines()
        tokens = self.parser.parse(markdown)

        elements = []

        block_types = {
            "heading_open": "heading",
            "paragraph_open": "paragraph",
            "fence": "code",
            "code_block": "code",
            "table_open": "table",
            "bullet_list_open": "list",
            "ordered_list_open": "list",
            "blockquote_open": "blockquote",
            "hr": "separator"
        }

        for i, token in enumerate(tokens):

            # Ignora elementos internos de listas, tabelas etc.
            if token.level != 0:
                continue

            if token.type not in block_types:
                continue

            if token.map is None:
                continue

            start, end = token.map

            # Recupera o texto original, sem reconstruir o Markdown.
            content = "\n".join(lines[start:end])

            element = {
                "type": block_types[token.type],
                "content": content
            }

            if token.type == "heading_open":
                element["level"] = int(token.tag[1])
                element["title"] = tokens[i + 1].content

            elements.append(element)

        return elements
