"""
步骤4：效果评测 + A/B 测试（对应简历"经 A/B 测试多版 Prompt，降低幻觉"）
用一组测试集量化：召回准确率、幻觉率（无答案问题是否老实拒答）
"""
from step2_embed_store import build_vectorstore, get_retriever
from step3_prompt_llm import build_rag_chain, PROMPT_A, PROMPT_B, PROMPT_C

# 测试集：(问题, 期望答案里应包含的关键信息, 是否应该拒答)
TEST_SET = [
    ("工作满3年年假多少天？", "10 天", False),
    ("一线城市住宿费上限？", "500", False),
    ("公积金缴纳比例是多少？", "12%", False),
    ("试用期工资是转正的多少？", "80%", False),
    ("公司食堂几点开门？", "", True),          # 知识库没有 -> 应拒答
    ("公司年会抽奖一等奖是什么？", "", True),   # 知识库没有 -> 应拒答
]


def evaluate(prompt_name, tpl):
    db = build_vectorstore(rebuild=False)
    retriever = get_retriever(db, 'similarity', k=2)
    chain = build_rag_chain(retriever, tpl)

    correct = 0
    refused_ok = 0
    total_answerable = 0
    total_unanswerable = 0

    for q, keyword, should_refuse in TEST_SET:
        answer = chain.invoke(q)
        if should_refuse:
            total_unanswerable += 1
            # 判断是否老实拒答（包含"未找到/没有/无法"等）
            if any(w in answer for w in ['未找到', '没有', '无法', '不包含']):
                refused_ok += 1
                correct += 1
        else:
            total_answerable += 1
            if keyword and keyword in answer:
                correct += 1

    acc = correct / len(TEST_SET) * 100
    return {
        'prompt': prompt_name,
        '总准确率': f"{acc:.1f}%",
        '正确数': f"{correct}/{len(TEST_SET)}",
        '幻觉拒答': f"{refused_ok}/{total_unanswerable}",
    }


def main():
    print("=" * 60)
    print("RAG 效果 A/B 测试报告（测试集 6 条：4 条有答案 + 2 条无答案）")
    print("=" * 60)
    results = [
        evaluate('A-无约束', PROMPT_A),
        evaluate('B-有约束', PROMPT_B),
        evaluate('C-强约束+引用', PROMPT_C),
    ]
    for r in results:
        print(f"\nPrompt {r['prompt']}")
        print(f"  总准确率 : {r['总准确率']} ({r['正确数']})")
        print(f"  幻觉拒答 : {r['幻觉拒答']}  ← 无答案问题是否老实说\"不知道\"")


if __name__ == '__main__':
    main()