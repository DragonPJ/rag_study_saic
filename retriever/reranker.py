from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
import numpy as np
from langchain_openai import ChatOpenAI
from langchain_classic.retrievers.document_compressors.base import BaseDocumentCompressor
from langchain_core.documents import Document
from typing import Sequence
from langchain_classic.callbacks.manager import Callbacks
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
import os
import time
import json
from datetime import datetime
import hashlib
from logger.token_stats import print_usage_tokens
import requests
from typing import List, Optional
from pydantic import Field, BaseModel, field_validator
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

def get_base_reranker():
    model_name = "D:\\HF\\bge-reranker-v2-m3"
    model = HuggingFaceCrossEncoder(
        model_name=model_name,
        model_kwargs={
            "device": "cuda"
        })
    reranker = CrossEncoderReranker(
    model=model,
    top_n=8
    )
    return reranker

def get_threshold_reranker():
    # model_name = "D:\\HF\\bge-reranker-v2-m3"
    # model = HuggingFaceCrossEncoder(model_name=model_name)
    reranker = LLMListwiseReranker(
        api_key='',
        model='xiaomimimo/mimo-v2-flash',
        top_n=20,
        score_threshold=0.8)
    return reranker


class APIRerankerCompressor(BaseDocumentCompressor):
    api_key: str = Field(...)
    model: str = Field(...)
    top_n: int = Field(default=20)
    score_threshold: float = Field(default=0.8)
    api_url: str = Field(default="https://api.jiekou.ai/openai/v1/rerank")
    timeout: int = Field(default=10)

    def compress_documents(
        self,
        documents: List[Document],
        query: str,
        callbacks: Optional[Callbacks] = None
    ) -> List[Document]:
        if not documents:
            return []

        texts = [d.page_content for d in documents]

        start_time = time.time()

        results = self._call_rerank_api(
            query=query,
            documents=texts
        )
        end_time = time.time()
        waste_time = end_time - start_time

        scored_docs = []
        dump_docs = []
        for item in results:
            index = item['index']
            doc = item['document']['text']
            score = item["relevance_score"]
            scored_docs.append((doc, score))
            dump_docs.append({"index":index, 'score': score, 'reason':'无'})
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        dump_docs.sort(key=lambda x: x['score'], reverse=True)

        results_dump = RankedDocuments(ratings=dump_docs)
        dump_path = dump_rerank_result(
            query=query,
            model=self.model,
            documents=documents,
            ratings=results_dump.ratings,
            output_dir="rerank_logs/api_reranker/",
            rerank_time=waste_time
        )
        print(f"Rerank result dumped to: {dump_path}")
        final_docs = [item[0] for item in scored_docs]
        return final_docs

    def _call_rerank_api(self, query: str, documents: List[str]):
        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": self.top_n
        }

        headers = {
            "Authorization": self.api_key,
            "Content-Type": "application/json"
        }

        resp = requests.post(
            self.api_url,
            headers=headers,
            json=payload,
            timeout=self.timeout
        )

        resp.raise_for_status()
        data = resp.json()

        return data["results"]

class DocumentAnalysis(BaseModel):
    index: int = Field(description="The index of the document (0-based).")
    score: float = Field( description="Relevance score: 1.0 (highly relevant), 0.8 (possibly relevant), or 0.0 (irrelevant).")
    reason: Optional[str] = Field(default='无', description="A very concise reason for the score, strictly under 20 Chinese characters.")
    # 可选：增加校验器强制分数归档
    # @field_validator('score')
    # def normalize_score(cls, v):
    #     if v >= 0.9: return 1.0
    #     if v >= 0.5: return 0.8
    #     return 0.0

class RankedDocuments(BaseModel):
    ratings: List[DocumentAnalysis] = Field(description="List of ratings for the provided documents")

parser = PydanticOutputParser(pydantic_object=RankedDocuments)

class LLMListwiseReranker(BaseDocumentCompressor):
    api_key: str = Field(...)
    model: str = Field(...)
    top_n: int = Field(default=8)
    score_threshold: float = Field(default=0.8)
    api_url: str = Field(default="https://api.jiekou.ai/openai/v1/")
    timeout: int = Field(default=10)

    def compress_documents(
            self,
            documents: Sequence[Document],
            query: str,
            callbacks=None
    ) -> Sequence[Document]:
        if not documents:
            return []

        input_docs = documents[:20]
        start_time = time.time()

        doc_texts = []
        for i, doc in enumerate(input_docs):
            content_snippet = doc.page_content.replace("\n", " ")
            doc_texts.append(f"[{i}] {content_snippet}")

        formatted_docs = "\n\n".join(doc_texts)

        prompt_template ="""
        You are a strict relevance evaluator for a retrieval system.
        Analyze the relevance of the following documents to the user query.

        Query: {query}

        Documents:
        {formatted_docs}

        Instructions:
        1. Assign a score using ONLY these three levels:
        - 1.0: Completely relevant (contains the exact answer).
        - 0.8: Partially relevant (provides context or related info).
        - 0.0: Irrelevant.
        2. Provide a VERY concise reason (max 20 Chinese characters) for your score.
        3. Return the output as a JSON list containing index, score, and reason.
       
        {format_instructions}
        """
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["query", "formatted_docs"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )
        llm = ChatOpenAI(
            model=self.model,
            temperature=0,
            openai_api_base=self.api_url
        )
        # 3. 执行 Chain
        rerank_chain = prompt | llm | RunnableLambda(print_usage_tokens)|parser

        try:
            result = rerank_chain.invoke({
                "query": query,
                "formatted_docs": formatted_docs
            })
            end_time = time.time()
            rerank_waste_time = end_time - start_time
            dump_path = dump_rerank_result(
                query=query,
                model=self.model,
                documents=input_docs,
                ratings=result.ratings,
                output_dir="rerank_logs/",
                rerank_time=rerank_waste_time
            )
            print(f"Rerank result dumped to: {dump_path}")

            scored_docs = []
            rating_map = {r.index: r for r in result.ratings}

            for i, doc in enumerate(input_docs):
                r = rating_map.get(i)
                score = r.score if r else 0.0
                if score < self.score_threshold:
                    continue
                doc.metadata["relevance_score"] = score
                doc.metadata["relevance_reason"] = r.reason
                scored_docs.append((doc, score))

            scored_docs.sort(key=lambda x:x[1], reverse=True)
            final_docs = [item[0] for item in scored_docs]
            return final_docs

        except Exception as e:
            print(f"Listwise reranking failed: {e}")
            # 降级策略：如果解析失败，直接返回原顺序的前 N 个
            return documents

def dump_rerank_result(
    query: str,
    model: str,
    rerank_time: float,
    documents: Sequence[Document],
    ratings: List[DocumentAnalysis],
    output_dir: str = "rerank_logs/",

):
    os.makedirs(output_dir, exist_ok=True)

    # 用 query 生成一个稳定但不超长的文件名
    query_hash = hashlib.md5(query.encode("utf-8")).hexdigest()[:8]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{timestamp}_{query_hash}"

    json_path = os.path.join(output_dir, f"{base_name}.json")
    txt_path = os.path.join(output_dir, f"{base_name}.txt")


    json_data = {
        "query": query,
        "model": model,
        "timestamp": timestamp,
        "documents": []
    }

    for idx, r in enumerate(ratings):
        json_data["documents"].append({
            "index": idx,
            "score": r.score,
            "reason": r.reason ,
            "content": documents[idx].page_content,
            "metadata": documents[idx].metadata or {}
        })

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Query: {query}\n")
        f.write(f"Model:{model}\n")
        f.write(f"Rerank_time:{rerank_time:.2f}s\n\n")

        for idx, r in enumerate(ratings):
            f.write(f"[{idx}]\n")
            f.write(f"Score: {r.score}\n")
            f.write(f"Reason: {r.reason}")
            f.write("Content:\n")
            f.write(documents[idx].page_content.strip())
            f.write("\n\n" + "-" * 40 + "\n\n")
    return output_dir



