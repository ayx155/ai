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

# 初始化通义客户端
client = OpenAI(api_key=api_key, base_url=base_url)

# 1. 加载并切分文档
loader = TextLoader("test.txt", encoding="utf-8")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=350,
    chunk_overlap=60
)
split_docs = splitter.split_documents(docs)
text_list = [d.page_content for d in split_docs]

# 2. 嵌入向量
def get_emb(text):
    res = client.embeddings.create(model="text-embedding-v2", input=text)
    return res.data[0].embedding

vec_list = [get_emb(t) for t in text_list]

# 3. 构建向量库
db = FAISS.from_embeddings(
    text_embeddings=list(zip(text_list, vec_list)),
    embedding=None
)

# 4. 相似度检索 + 带历史简易上下文
chat_history = []

def rag_chat(question):
    # 检索相关片段
    related = db.similarity_search(question, k=3)
    context = "\n".join([d.page_content for d in related])

    # 拼接历史对话 + 知识库
    messages = chat_history.copy()
    messages.append({
        "role": "user",
        "content": f"参考知识库内容回答问题，禁止编造外部信息：\n知识库：{context}\n问题：{question}"
    })

    resp = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.2
    )
    ans = resp.choices[0].message.content

    # 保存对话历史
    chat_history.append({"role":"user","content":question})
    chat_history.append({"role":"assistant","content":ans})
    return ans

# 5. 交互
print("✅ Day6 带对话记忆RAG 启动｜输入exit退出")
while True:
    q = input("你：")
    if q.lower() == "exit":
        break
    print("AI：", rag_chat(q), "\n")