from retriever.retriever import run_retrieval, run_generation, run_retrieval_with_score
query = '尚界 H5 增程版配备的发动机具体参数如何？它是否直接参与驱动车轮'
#"？"
documents = run_retrieval_with_score(query)
print('Done!')