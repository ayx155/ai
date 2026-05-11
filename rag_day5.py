from dotenv import load_dotenv
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from openai import OpenAI

# 加载环境变量
load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
model_name = os.getenv("MODEL_NAME")

# 1. 加载txt文档
loader = TextLoader("test.txt", encoding="utf-8")
documents = loader.load()

# 2. 文本切块
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=80
)
texts = text_splitter.split_documents(documents)
text_list = [t.page_content for t in texts]

# 3. 初始化通义客户端
client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

# 4. 手动获取嵌入向量
def get_emb(text):
    res = client.embeddings.create(
        model="text-embedding-v2",
        input=text
    )
    return res.data[0].embedding

# 批量向量化
vecs = [get_emb(t) for t in text_list]

# 5. 构建FAISS向量库
db = FAISS.from_embeddings(
    text_embeddings=list(zip(text_list, vecs)),
    embedding=None
)

# 6. 自定义RAG问答（带提示词优化）
def rag_answer(question):
    # 相似度检索
    related_docs = db.similarity_search(question, k=3)
    context = "\n".join([doc.page_content for doc in related_docs])

    # 专业限定提示词
    prompt = f"""
你是专业知识库问答助手，严格只根据下面提供的文档内容回答，
不要编造、不要回答文档以外的知识，回答简洁准确。

参考文档：
{context}

用户问题：{question}
"""
    resp = client.chat.completions.create(
        model=model_name,
        messages=[{"role":"user","content":prompt}],
        temperature=0.2
    )
    return resp.choices[0].message.content

# 7. 交互入口
print("✅ Day5 优化版RAG 启动成功！输入exit退出")
while True:
    q = input("你：")
    if q.lower() == "exit":
        break
    ans = rag_answer(q)
    print("AI：", ans, "\n")