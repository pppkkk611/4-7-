# ==============================================
# 项目名称：Python报错知识库问答机器人
# 开发人员：庞宇恒
# 开发日期：2026-06-21
# 功能说明：读取本地Python报错知识库PDF，基于DeepSeek实现文档问答，仅依据知识库输出报错修复方案
# 版本：V1.0 无向量库稳定版，规避chromadb、langchain各类导入兼容报错
# 文件固定路径：D:\work\llm_api_project\Python报错知识库.pdf
# ==============================================

import os
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# 加载环境变量
load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_KEY"),
    base_url=os.getenv("DEEPSEEK_ENDPOINT")
)

# 配置常量
PDF_FIX_PATH = r"D:\work\llm_api_project\Python报错知识库.pdf"
FAISS_INDEX_PATH = "./faiss_kb_index"
# 向量模型（本地轻量嵌入，无需API）
EMBED_MODEL = "all-MiniLM-L6-v2"
# 检索参数
TOP_K = 3  # 每次取相似度最高3块知识库内容

# ---------------------- 1. PDF文本读取 ----------------------
def read_kb_pdf() -> str:
    full_content = ""
    reader = PdfReader(PDF_FIX_PATH)
    for page_idx, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()
        if page_text:
            full_content += f"【页码{page_idx}】\n{page_text}\n\n"
    return full_content

# ---------------------- 2. 文本分块（Chunk） ----------------------
def split_text_chunks(raw_text: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,       # 单块字符长度，适配报错案例
        chunk_overlap=120,    # 块重叠，避免解决方案被切割断裂
        separators=["\n\n", "\n", "###", "##", "#", "。"]
    )
    chunks = splitter.split_text(raw_text)
    print(f"文本分割完成，共生成 {len(chunks)} 个知识库片段")
    return chunks

# ---------------------- 3. FAISS向量库构建/加载 ----------------------
def build_faiss_vectorstore(chunks):
    # 初始化嵌入模型
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    # 存在本地索引则直接加载，否则新建
    if os.path.exists(FAISS_INDEX_PATH):
        vector_store = FAISS.load_local(FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
        print("✅ 加载本地FAISS向量库成功")
    else:
        vector_store = FAISS.from_texts(chunks, embeddings)
        vector_store.save_local(FAISS_INDEX_PATH)
        print("✅ 新建FAISS向量库并持久化本地")
    # 生成检索器
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    return retriever

# ---------------------- 4. 检索函数：根据报错获取相关知识库片段 ----------------------
def search_related_kb(retriever, user_query: str) -> str:
    # 替换 get_relevant_documents → retriever.invoke()
    docs = retriever.invoke(user_query)
    # 拼接检索结果上下文
    context_blocks = []
    for idx, doc in enumerate(docs, start=1):
        context_blocks.append(f"=====相关片段{idx}=====\n{doc.page_content}")
    return "\n\n".join(context_blocks)

# ---------------------- 主问答循环 ----------------------
if __name__ == "__main__":
    # 1. 加载并处理知识库
    raw_kb = read_kb_pdf()
    text_chunks = split_text_chunks(raw_kb)
    kb_retriever = build_faiss_vectorstore(text_chunks)

    print("✅ Python报错知识库向量检索系统加载完成！")
    print("💡 输入 exit 即可退出程序\n")

    while True:
        user_error_input = input("请输入报错信息/异常名称：").strip()
        if user_error_input.lower() == "exit":
            print("📕 报错问答程序已结束")
            break
        if not user_error_input:
            print("⚠️ 请输入有效报错内容！\n")
            continue

        # 关键：先检索相关片段，不再全量喂文本
        related_context = search_related_kb(kb_retriever, user_error_input)

        prompt_template = f"""你是专业Python报错排查工程师，只能依据下方检索到的《Python常见报错解决方案知识库》片段回答，禁止编造任何不存在的解决方法。
如果检索内容完全不匹配当前报错，直接回复：【知识库未收录该错误，请核对完整报错信息】

=====检索到的知识库片段开始=====
{related_context}
=====检索到的知识库片段结束=====

用户当前报错问题：{user_error_input}
输出严格遵循以下规范：
1. 报错类型与产生原因
2. 复现错误的示例代码
3. 完整修复后的代码
"""
        # 调用DeepSeek
        response = client.chat.completions.create(
            model="deepseek-v4-flash",
            messages=[{"role": "user", "content": prompt_template}],
            temperature=0
        )
        print("\n===========完整解决方案===========")
        print(response.choices[0].message.content)
        print("===================================\n")