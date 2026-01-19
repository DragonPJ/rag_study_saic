from vector_stores.create_chromadb import load_chroma
from retriever.reranker import get_base_reranker, get_threshold_reranker
from logger.token_stats import print_usage_tokens
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.runnables import RunnableLambda
import os
import time
import matplotlib.pyplot as plt
os.environ['OPENAI_API_KEY']=""

MODEL_NAME = "xiaomimimo/mimo-v2-flash"

def run_retrieval_with_score(question, k=30):
    vectordb = load_chroma()

    t_start = time.perf_counter()
    results = vectordb.similarity_search_with_score(
        question,
        k=k
    )
    t_end = time.perf_counter()

    docs = []
    embed_scores = []
    for doc, score in results:
        doc.metadata["embedding_score"] = score
        docs.append(doc)
        embed_scores.append(score)
    sorted(docs, key=lambda x:x.metadata["embedding_score"], reverse=True)
    with open('./embed_log4.txt', 'w', encoding='utf-8') as f:
        for doc in docs:
            f.write(f'{doc.metadata['embedding_score']}\n')
            f.write(f'{doc.page_content[:100]}\n\n')
    embed_scores.sort(reverse=False)
    print('embed_scores:\n', embed_scores)
    plt.figure()
    plt.scatter(range(30),embed_scores)
    plt.ylabel("scores")
    plt.title("Embedding")
    plt.savefig("embed_stat4.png")
    plt.show()
    return {
        "docs": docs,
        "time": t_end - t_start
    }


def get_retriever(
    k: int = 20
):
    vectordb = load_chroma()
    return vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": k,
        }
    )


def run_retrieval(question):
    """阶段一：仅执行检索"""
    # retriever = get_retriever(20)
    base_retriever = get_retriever()
    base_compressor = get_threshold_reranker()
    retriever = ContextualCompressionRetriever(
        base_retriever=base_retriever,
        base_compressor=base_compressor
    )
    t_start = time.perf_counter()
    docs = retriever.invoke(question)
    t_end = time.perf_counter()
    return {
        "docs": docs,
        "time": (t_end - t_start)
    }

def run_generation(question, docs):
    """阶段二：仅执行生成"""
    # 构建 Prompt
    with open("prompts.txt", "r", encoding="utf-8") as f:
        prompt_template = f.read()

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    # llm = OllamaLLM(model="qwen3:4b")

    llm = ChatOpenAI(
        model=MODEL_NAME,
        temperature=0.2,
        openai_api_base="https://api.jiekou.ai/openai/v1"
    )

    chain = (
            {
                "context": lambda _: docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | llm
            | RunnableLambda(print_usage_tokens)
            | StrOutputParser()
    )
    return chain.invoke(question)

def generation_only_llm(question):
    llm = ChatOpenAI(
        model=MODEL_NAME,
        temperature=0.2,
        openai_api_base="https://api.jiekou.ai/openai/v1"
    )

    chain = ( llm
            | StrOutputParser()
    )
    return chain.stream(question)

