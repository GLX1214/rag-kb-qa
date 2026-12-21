"""
RAG 本地知识库问答系统 - 命令行入口
用法：
  python main.py build   # 构建/重建向量库（读取文档->清洗->分块->Embedding->入库）
  python main.py demo    # 完整链路演示问答
  python main.py eval    # A/B 测试评测
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from step1_load_chunk import load_document, split_document
from step2_embed_store import build_vectorstore, get_retriever
from step3_prompt_llm import build_rag_chain, PROMPT_C


def cmd_build():
    text = load_document('data/company_policy.txt')
    print(f"[1] 读取并清洗文档完成，共 {len(text)} 字")
    chunks = split_document(text, 150, 30)
    print(f"[2] 分块完成，共 {len(chunks)} 块，示例：{chunks[0].page_content[:50]}...")
    db = build_vectorstore(chunk_size=150, chunk_overlap=30, rebuild=True)
    print(f"[3] Embedding + 存入 ChromaDB 完成，共 {db._collection.count()} 条向量")


def cmd_demo():
    db = build_vectorstore(rebuild=False)
    retriever = get_retriever(db, 'similarity', k=2)
    chain = build_rag_chain(retriever, PROMPT_C)
    print("=" * 60)
    print("RAG 知识库问答演示（输入 q 退出）")
    print("=" * 60)
    questions = [
        "工作满3年年假多少天？",
        "一线城市住宿费上限是多少？",
        "公积金缴纳比例是多少？",
        "公司食堂几点开门？",  # 知识库没有 -> 应拒答
    ]
    for q in questions:
        print(f"\n[问] {q}")
        print(f"[答] {chain.invoke(q)}")


def cmd_eval():
    import evaluate
    evaluate.main()


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'demo'
    {'build': cmd_build, 'demo': cmd_demo, 'eval': cmd_eval}.get(cmd, cmd_demo)()