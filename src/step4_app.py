"""
步骤4：能力封装与接口联调（对应简历"基于 LangChain 完成能力封装与接口联调"）
用 Flask 把 RAG 能力封装成标准 HTTP 接口
"""
from flask import Flask, request, jsonify
from step2_embed_store import build_vectorstore, get_retriever
from step3_prompt_llm import build_rag_chain, PROMPT_B

app = Flask(__name__)

# 服务启动时构建一次向量库和链路（真实项目里会用全局变量/单例）
print("[初始化] 加载向量库...")
_db = build_vectorstore(rebuild=False)
_retriever = get_retriever(_db, 'similarity', k=2)
_chain = build_rag_chain(_retriever, PROMPT_B)


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/api/ask', methods=['POST'])
def ask():
    """问答接口"""
    data = request.get_json() or {}
    question = data.get('question', '').strip()
    if not question:
        return jsonify({'code': 400, 'msg': 'question 不能为空'}), 400
    try:
        answer = _chain.invoke(question)
        # 接口联调：返回答案 + 召回片段数
        docs = _retriever.invoke(question)
        return jsonify({
            'code': 200,
            'question': question,
            'answer': answer,
            'retrieved_chunks': len(docs),
        })
    except Exception as e:
        return jsonify({'code': 500, 'msg': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=False)