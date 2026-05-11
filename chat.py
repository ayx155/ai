from openai import OpenAI
from dotenv import load_dotenv
import os

# 加载.env文件
load_dotenv()

# 读取配置
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
model = os.getenv("MODEL_NAME")

# 打印配置信息（方便排查）
print("=== 配置信息检查 ===")
print(f"API Key前5位: {api_key[:5] if api_key else '未读取到'}")
print(f"Base URL: {base_url}")
print(f"模型: {model}")

# 初始化客户端
client = OpenAI(api_key=api_key, base_url=base_url)

# 主程序入口（关键！必须要有这一段）
if __name__ == "__main__":
    print("\n=== 开始对话，输入 exit 退出 ===")
    while True:
        user_input = input("你: ")
        if user_input.lower() in ["exit", "quit", "q"]:
            print("助手: 再见！")
            break
        
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": user_input}]
            )
            print(f"助手: {response.choices[0].message.content}\n")
        except Exception as e:
            print(f"❌ 出错了: {e}\n")