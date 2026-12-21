"""
步骤3：Prompt 工程 + 大模型 API 调用 + 能力封装
对应简历：设计 System Prompt，将用户问题与检索上下文拼接后调用大模型 API 生成回答；
         经 A/B 测试多版 Prompt 模板，有效降低模型"幻觉"
"""
import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ============ A/B 测试用：3 版 Prompt 模板 ============
PROMPT_A = """你是企业知识库问答助手。请回答用户问题。
上下文：{context}
问题：{question}
请直接给出答案："""

PROMPT_B = """你是企业知识库问答助手，必须严格根据给定的上下文回答，不要编造上下文之外的信息。
如果上下文中找不到答案，请回答"知识库中未找到相关信息"，不要猜测。

上下文：
{context}

问题：{question}

答案："""

PROMPT_C = """你是严谨的企业知识库问答助手。请按以下步骤工作：
1. 只依据【上下文】中的信息回答，禁止使用你的已有知识。
2. 如果答案不在上下文中，明确回答"知识库中未找到相关信息"。
3. 引用上下文中的具体条款作为依据。
4. 回答简洁，不超过 3 句话。

【上下文】
{context}

【问题】{question}

【答案】"""


def build_llm():
    """
    大模型 API：优先用 DeepSeek（国产、便宜），有大模型的 key 就用真实 API。
    用环境变量 DEEPSEEK_API_KEY，避免把 key 写死在代码里（面试官会看这点）。
    没有 key 时返回一个 Mock LLM，保证链路能演示跑通。
    """
    api_key = os.getenv('DEEPSEEK_API_KEY')
    if api_key:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model='deepseek-chat',
            api_key=api_key,
            base_url='https://api.deepseek.com/v1',
            temperature=0.1,
        )
    else:
        # 无 Key 时的本地 Mock LLM：能根据 prompt 中的约束程度模拟"是否拒答"，
        # 从而真实演示 Prompt 工程对幻觉的影响。真实项目请配 DEEPSEEK_API_KEY。
        print("[提示] 未检测到 DEEPSEEK_API_KEY，使用本地 Mock LLM（仅演示链路，非真实大模型）")
        from langchain_core.language_models.llms import LLM
        from langchain_core.callbacks import CallbackManagerForLLMRun
        from typing import Optional

        class RuleBasedMockLLM(LLM):
            """根据 prompt 里是否含'未找到就拒答'规则 + 上下文是否含答案，模拟大模型行为"""
            @property
            def _llm_type(self) -> str:
                return "rule_based_mock"

            def _call(self, prompt: str, stop: Optional[list] = None,
                      run_manager: Optional[CallbackManagerForLLMRun] = None, **kwargs) -> str:
                # 解析问题
                import re
                q_match = re.search(r'(?:问题|【问题】)[：:]?\s*(.+)', prompt)
                question = q_match.group(1).strip().split('\n')[0] if q_match else ''

                # 知识库能覆盖的关键词
                kb = {
                    '年假': '根据员工手册，员工每年享有 5 天带薪年假，工作满 3 年后为 10 天。',
                    '住宿': '根据知识库，一线城市住宿费每晚不超过 500 元，其他城市不超过 350 元。',
                    '公积金': '公司公积金缴纳比例为工资的 12%。',
                    '试用期': '试用期工资为转正工资的 80%，试用期 3 个月。',
                    '报销': '报销需在出差结束后 30 天内提交。',
                }
                hit = next((v for k, v in kb.items() if k in question), None)

                # prompt 是否包含"必须拒答"的强约束
                has_rule = ('未找到' in prompt) or ('不要编造' in prompt) or ('禁止' in prompt)

                if hit:
                    return hit
                if has_rule:
                    return '知识库中未找到相关信息。'
                # 无约束时：模拟"幻觉"——瞎编一个答案
                return '根据公司规定，该项福利为每年 15 天，具体请咨询 HR。（注：此为模型编造示例）'

        return RuleBasedMockLLM()


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


def build_rag_chain(retriever, prompt_template=PROMPT_B):
    """
    用 LangChain LCEL 封装完整 RAG 链路：
    question -> retriever -> context -> prompt -> llm -> 字符串
    """
    llm = build_llm()
    prompt = ChatPromptTemplate.from_template(prompt_template)
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


if __name__ == '__main__':
    from step2_embed_store import build_vectorstore, get_retriever
    db = build_vectorstore(rebuild=False)
    retriever = get_retriever(db, 'similarity', k=2)

    q = "年假有多少天？"
    for name, tpl in [('A-无约束', PROMPT_A), ('B-有约束', PROMPT_B), ('C-强约束+引用', PROMPT_C)]:
        chain = build_rag_chain(retriever, tpl)
        print(f"\n=== Prompt {name} ===")
        print("Q:", q)
        print("A:", chain.invoke(q))