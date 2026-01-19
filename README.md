# 企业知识库开发研究

## Disclaim
本demo仅用于企业知识库研究

## Quick Start

git项目并打开项目目录
```bash
conda create -n rag_study python=3.12
conda activate rag_study
pip install -e . -r requirements.txt
```
本demo主要使用langchain框架，如何提示相关的包导入错误，根据提示pip一下就好

langchain的学习参考[langchain doc](https://docs.langchain.com/oss/python/langchain/overview),其中使用的langchain版本是v1.1.0，很多接口已经调整，网上的教程和ai不太准

## Usage
使用streamlit仿前端,界面的代码在query_kb.py中，调试RAG pipeline中的各组件请使用debug.py
```bash
streamlit run query_kb.py
```
提示：需要将reranker和retriever中的AIP_KEY替换一下


