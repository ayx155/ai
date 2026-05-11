from dotenv import load_dotenv
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
import numpy as np

# ===================== 加载配置 =====================
load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
model_name = os.getenv("MODEL_NAME")

# ===================== 加载TXT =====================
loader = TextLoader("test.txt", encoding="utf-8")
documents = loader.load()

# ===================== 切分文本（只留纯字符串） =====================
text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
texts = text_splitter.split_documents(documents)

# 关键：只提取纯文本，彻底解决通义报错！
text_list = [t.page_content for t in texts]

# ===================== 手动调用通义嵌入（最稳） =====================
from openai import OpenAI
client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

def get_embedding(text):
    rsp = client.embeddings.create(
        model="text-embedding-v2",
        input=text
    )
    return rsp.data[0].embedding

# 手动构建向量（不依赖 Langchain 嵌入类，彻底不报错）
embeddings = [get_embedding(text) for text in text_list]

# 构建向量库
db = FAISS.from_embeddings(
    text_embeddings=list(zip(text_list, embeddings)),
    embedding=None
)

# ===================== AI模型 =====================
llm = ChatOpenAI(
    api_key=api_key,
    base_url=base_url,
    model=model_name,
    temperature=0.3
)

# ===================== 问答 =====================
print("✅ Day4 RAG 向量检索版 启动成功！输入 exit 退出")
while True:
    q = input("你：")
    if q.lower() == "exit":
        break

    # 检索
    docs = db.similarity_search(q, k=2)
    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"根据以下资料回答问题：\n{context}\n\n问题：{q}"
    res = llm.invoke(prompt)
    print("AI：", res.content, "\n")