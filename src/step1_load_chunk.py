"""
步骤1：读取非结构化文档 + 文本清洗 + 分块（Chunking）
对应简历：使用 Python 读取非结构化文档，完成文本清洗与分块处理
"""
import re
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text: str) -> str:
    """清洗：去除多余空白、统一换行、去掉不可见字符"""
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'[ \t]+', ' ', text)          # 多个空格/制表符合并为一个
    text = re.sub(r'\n{3,}', '\n\n', text)        # 3个以上换行合并为2个
    text = re.sub(r'[^\S\n]', ' ', text)          # 去掉非换行的空白控制符
    return text.strip()


def load_document(path: str) -> str:
    """读取非结构化文本（真实项目里这里会是 PDF/Word 解析）"""
    content = Path(path).read_text(encoding='utf-8')
    return clean_text(content)


def split_document(text: str, chunk_size: int = 150, chunk_overlap: int = 30):
    """
    分块：按字符递归切分，优先在段落/句号处切
    可调整 chunk_size / chunk_overlap 做对比实验
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", "，", " "],
        length_function=len,
    )
    return splitter.create_documents([text])


if __name__ == '__main__':
    raw = load_document('data/company_policy.txt')
    print(f"清洗后文档字数：{len(raw)}")
    print("=" * 50)

    for size, overlap in [(100, 20), (150, 30), (250, 50)]:
        chunks = split_document(raw, size, overlap)
        print(f"\nchunk_size={size}, overlap={overlap} -> 共 {len(chunks)} 块")
        print(f"  第1块预览：{chunks[0].page_content[:60]}...")