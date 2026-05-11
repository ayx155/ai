# RAG智能问答系统
这是一个基于LangChain和OpenAI API构建的检索增强生成（RAG）项目，支持上传文档并进行智能问答。

## 项目文件说明
- `chat.py`：项目主程序，实现完整的问答功能
- `rag_day3~7.py`：项目开发过程的迭代记录
- `test.txt`：用于测试的示例文档
- `.env.example`：环境变量配置模板，需填入你的OpenAI API密钥
- `requirements.txt`：项目依赖清单

## 快速运行
1.  安装依赖：`pip install -r requirements.txt`
2.  复制 `.env.example` 为 `.env`，填入你的OpenAI API密钥
3.  运行主程序：`python chat.py`