"""
步骤2：Embedding 向量化 + 存入 ChromaDB + 建立语义检索索引 + 检索策略
对应简历：调用 Embedding 模型将文本向量化存入 ChromaDB，建立语义检索索引；
         通过调整分块粒度与检索策略持续提升召回准确率
"""
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from step1_load_chunk import load_document, split_document

DATA_PATH = 'data/company_policy.txt'
PERSIST_DIR = 'chroma_db'
MODEL_NAME = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'


def build_embeddings():
    """中文 Embedding 模型（本地运行，无需 API；首次会下载模型）"""
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True},  # 向量归一化，便于余弦相似度
    )


def build_vectorstore(chunk_size=150, chunk_overlap=30, rebuild=True):
    """构建向量库并持久化"""
    embeddings = build_embeddings()
    if rebuild:
        text = load_document(DATA_PATH)
        chunks = split_document(text, chunk_size, chunk_overlap)
        print(f"分块数：{len(chunks)}")
        vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=PERSIST_DIR,
        )
        vectordb.persist()
        return vectordb
    else:
        return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)


def get_retriever(vectordb, search_type='similarity', k=3, score_threshold=None):
    """
    检索策略：
    - similarity: 纯相似度 Top-K
    - mmr: 最大边际相关性，兼顾相关性与多样性
    """
    search_kwargs = {'k': k}
    if score_threshold is not None:
        search_kwargs['score_threshold'] = score_threshold
    return vectordb.as_retriever(search_type=search_type, search_kwargs=search_kwargs)


if __name__ == '__main__':
    db = build_vectorstore(chunk_size=150, chunk_overlap=30)
    print("向量库构建完成，已持久化到 chroma_db/")

    questions = ["年假有多少天？", "住宿费标准是多少？", "公积金比例？"]
    for strategy in ['similarity', 'mmr']:
        retriever = get_retriever(db, search_type=strategy, k=2)
        print(f"\n=== 检索策略：{strategy} ===")
        for q in questions:
            docs = retriever.invoke(q)
            print(f"Q: {q}")
            print(f"  召回 {len(docs)} 块 | 首块: {docs[0].page_content[:50]}...")