from dotenv import load_dotenv
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from openai import OpenAI

# 加载配置
load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
model_name = os.getenv("MODEL_NAME")

# 初始化通义客户端
client = OpenAI(api_key=api_key, base_url=base_url)

# 1. 加载TXT + 文本切分
loader = TextLoader("test.txt", encoding="utf-8")
raw_docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)
split_docs = splitter.split_documents(raw_docs)
text_list = [doc.page_content for doc in split_docs]

# 2. 生成嵌入向量
def get_embedding(text):
    res = client.embeddings.create(
        model="text-embedding-v2",
        input=text
    )
    return res.data[0].embedding

emb_list = [get_embedding(t) for t in text_list]

# 3. 构建FAISS向量库
db = FAISS.from_embeddings(
    text_embeddings=list(zip(text_list, emb_list)),
    embedding=None
)

# 4. 全局对话历史
chat_history = []

# 5. 完整版RAG核心（严格防幻觉、角色限定、上下文记忆）
def rag_chat_full(question):
    # 检索最相关文档片段
    related_docs = db.similarity_search(question, k=3)
    context = "\n".join([d.page_content for d in related_docs])

    # 专业系统提示词
    system_prompt = """
你是专属知识库问答助手，必须严格遵守规则：
1. 只能根据提供的参考文档内容回答
2. 文档没有的内容，直接回答：抱歉，知识库中没有相关信息
3. 禁止编造、禁止扩展外部知识、禁止瞎猜
4. 回答简洁清晰，条理分明
"""

    # 组装消息
    messages = [{"role":"system","content":system_prompt}]
    messages.extend(chat_history)
    messages.append({
        "role":"user",
        "content": f"参考文档：\n{context}\n\n用户问题：{question}"
    })

    # 调用大模型
    resp = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.1
    )
    answer = resp.choices[0].message.content

    # 记录对话历史
    chat_history.append({"role":"user","content":question})
    chat_history.append({"role":"assistant","content":answer})

    return answer

# 6. 交互入口
print("✅ Day7 RAG 七天终极完整版｜带记忆+防幻觉｜输入exit退出")
while True:
    q = input("你：")
    if q.lower() == "exit":
        break
    print("AI：", rag_chat_full(q), "\n")