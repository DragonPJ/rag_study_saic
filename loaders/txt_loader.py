from langchain_core.documents import Document

def load_txt(txt_path: str):
    with open(txt_path, 'r', encoding='utf-8') as f:
        content = f.read()
        documents = []
        doc = Document(
            page_content=content,
            metadata={"source":f'{txt_path}'}
        )
        documents.append(doc)
    return documents