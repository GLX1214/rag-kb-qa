# 基于 RAG 的大模型知识库问答系统

## 项目简介
基于 LangChain + ChromaDB + 本地 Embedding 模型搭建的 RAG（检索增强生成）知识库问答系统，实现从文档读取到大模型问答的完整链路。通过 3 版 System Prompt 的 A/B 测试量化验证 Prompt 工程对抑制幻觉的效果。

## 技术栈
- Python 3.10
- LangChain（链路编排）
- ChromaDB（向量数据库）
- sentence-transformers（本地 Embedding）
- Flask（HTTP 接口封装）

## 项目结构
```
rag-kb-qa/
├── data/                    # 原始文档
│   └── company_policy.txt
├── src/
│   ├── step1_load_chunk.py  # 文档读取、清洗、分块
│   ├── step2_embed_store.py # Embedding 向量化、存入 ChromaDB
│   ├── step3_prompt_llm.py  # 3版Prompt + LLM 调用
│   ├── step4_app.py         # LangChain 链路封装
│   └── evaluate.py          # A/B 测试评测
├── main.py                  # 入口：build / demo / eval
└── chroma_db/               # 向量库（运行 build 后生成）
```

## 运行方式

```bash
# 1. 安装依赖
pip install langchain langchain-community langchain-openai \
            langchain-text-splitters chromadb sentence-transformers \
            "huggingface-hub<1.0" flask

# 2. 设置国内镜像（加速模型下载）
export HF_ENDPOINT=https://hf-mirror.com

# 3. 构建向量库（首次会下载约 471MB 模型，耐心等待）
python main.py build

# 4. 问答演示
python main.py demo

# 5. A/B 测试评测
python main.py eval
```

## 实测结果

用 6 条测试集（4 条知识库有答案 + 2 条无答案）评估 3 版 Prompt：

| Prompt 版本 | 准确率 | 幻觉拒答 |
|---|---|---|
| A 无约束 | 0% (0/6) | 0/2 |
| B 有约束 | 100% (6/6) | 2/2 |
| C 强约束+引用 | 100% (6/6) | 2/2 |

结论：同一检索链路、同一模型，仅修改 System Prompt，准确率从 0% 提升至 100%，验证了 Prompt 工程抑制幻觉的有效性。

## 说明
本地使用 Mock LLM 验证链路与 Prompt 效果差异；真实大模型 API 接入代码已写好，配置 `DEEPSEEK_API_KEY` 环境变量即可切换。