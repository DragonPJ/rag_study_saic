from loaders.excel_loader import load_excel_line
from loaders.excel_loader import load_excel_column_cleaned
from loaders.txt_loader import load_txt
from vector_stores.create_chromadb import build_chroma

if __name__ == "__main__":
    docs = load_excel_line('./data/自动驾驶问题记录3.xlsx')
    build_chroma(docs)
    print(f"✅ 知识库构建完成，共 {len(docs)} 条记录")
