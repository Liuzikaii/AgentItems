"""
init_chat_model 初始化聊天模型
"""
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from demo.env_tool import *

google_common_llm: BaseChatModel = init_chat_model(
    model="gemini-2.5-flash-lite",
    model_provider="google_genai",
    api_key=GOOGLE_API_KEY
)

deepseek_reason_llm = init_chat_model(
    model="deepseek-reasoner",
    model_provider="deepseek",
    api_key=DEEPSEEK_API_KEY
)