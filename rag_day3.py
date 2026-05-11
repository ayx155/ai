from dotenv import load_dotenv
import os
from langchain_community.document_loaders import TextLoader
from langchain_openai import ChatOpenAI

# ===================== 1. 加载配置 =====================
load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
model_name = os.getenv("MODEL_NAME")

# ===================== 2. 加载文档 =====================
loader = TextLoader("test.txt", encoding="utf-8")
documents = loader.load()
full_text = documents[0].page_content

# ===================== 3. 初始化AI =====================
llm = ChatOpenAI(
    openai_api_key=api_key,
    openai_api_base=base_url,
    model_name=model_name,
    temperature=0.3
)

# ===================== 4. 开始问答 =====================
print("✅ Day3 简易版 RAG 启动成功！输入 exit 退出")
while True:
    q = input("你：")
    if q.lower() == "exit":
        break
    
    prompt = f"根据以下文档回答问题：\n{full_text}\n\n问题：{q}"
    result = llm.invoke(prompt)
    print("AI：", result.content, "\n")