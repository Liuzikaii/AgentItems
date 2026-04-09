"""
创建各类LLM大模型
"""
from langchain_deepseek import ChatDeepSeek
from langchain_google_genai import ChatGoogleGenerativeAI

from demo.env_tool import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, GOOGLE_API_KEY

deepseek_llm = ChatDeepSeek(
    model="deepseek-chat",
    api_key=DEEPSEEK_API_KEY,
    api_base=DEEPSEEK_BASE_URL,
)

google_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite", # 处理更复杂的逻辑推理时可切换为 Pro
    api_key=GOOGLE_API_KEY,
)