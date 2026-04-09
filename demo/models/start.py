"""
创建一个 Agent，调用工具回答用户问题
"""
# Base
import os
import sys
from http.client import responses

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic.v1.schema import schema

from demo.env_tool import *
os.environ["http_proxy"] = PROXY_URL
os.environ["https_proxy"] = PROXY_URL
import time
import asyncio

# Third
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.tools import tool

# DIY
from demo.llm import *
from demo.chat_model import *
from demo.struction_model import *


"""
#1 模型类调用
"""
def agent_demo():
    @tool
    def get_weather(location: str) -> str:
        """
        获取指定位置的天气信息
        :param location: 位置信息
        :return:
        """
        return f"{location}的天气晴朗，温度25摄氏度"

    agent = create_agent(
        model=google_llm,
        tools=[get_weather],
        system_prompt="""你是一个智能助手，可以回答用户的问题。当用户询问天气时，你可以调用工具获取天气信息。""",
    )

    # 调用 Agent
    resp  = agent.invoke({"messages": [{"role": "user", "content": "请告诉我北京的天气如何？"}]})

    print(type(resp))
    print(resp)

"""
#2 模型通用调用
"""
def model_custom_call():
    resp = google_common_llm.invoke("介绍一下你自己")

    print(type(resp))
    print(resp)

"""
#3 模型调用方式
1、Invoke
2、Stream Invoke
3、Batch Invoke
"""
def model_call_ways_demo():
    #1. Invoke
    # 单条消息调用模型
    resp = google_common_llm.invoke("介绍一下你自己")

    print(f"【1】type: {type(resp)} content: {resp}")

    # 字典格式的消息列表
    conversation = [
        {"role": "system", "content": "你是一个翻译助手，可以将汉语翻译成英文。"},
        {"role": "user", "content": "翻译：我喜欢写代码"},
        {"role": "assistant", "content": "The translation of '我喜欢写代码' is 'I like to write code'."},
        {"role": "user", "content": "翻译：我喜欢Agent开发"},
    ]
    resp = google_common_llm.invoke(conversation)
    print(f"【2】type: {type(resp)} content: {resp}")

    # 消息对象格式的消息列表
    conversation = [
        SystemMessage(content="你是一个翻译助手，可以将汉语翻译成英文。"),
        HumanMessage(content="翻译：我喜欢写代码"),
        AIMessage(content="The translation of '我喜欢写代码' is 'I like to write code'."),
        HumanMessage(content="翻译：我喜欢Agent开发")
    ]

    resp = google_common_llm.invoke(conversation)
    print(f"【3】type: {type(resp)} content: {resp}")

    #2. Stream Invoke
    resp = google_common_llm.stream("介绍一下你自己")
    for chunk in resp:
        print(f"{chunk.content}", end="|", flush=True)

    #3. Batch Invoke
    resp = google_common_llm.batch([
        "介绍一下你自己",
        "你能否介绍一下你的能力吗？",
        "请告诉我一些关于天空的信息"
    ])

    for idx, row in enumerate(resp):
        print(f"【{idx}】{row.content}")

    resp = google_common_llm.batch_as_completed([
        "介绍一下你自己",
        "你能否介绍一下你的能力吗？",
        "请告诉我一些关于天空的信息"
    ], config={"max_concurrency": 3})

    for idx, row in enumerate(resp):
        print(f"【{idx}】{row}")

"""
#4 异步调用模型
invoke,stream,batch前面加a即可 
"""

"""
5、模型结构输出
#1 Pydantic 结构
#2 TypeDict 结构
#3 JsonSchema 结构
"""

def pydantic_output():

    # model_with_structured_output = google_common_llm.with_structured_output(Food)
    # resp = model_with_structured_output.invoke("今天猪肉价格")

    model_with_structured_output = google_common_llm.with_structured_output(Menu)
    resp = model_with_structured_output.invoke("今天菜单上的食物有哪些？")

    print(f"type: {type(resp)} content: {resp}")


def typedict_output():

    # model_with_structured_output = google_common_llm.with_structured_output(TypeDictFood)
    # resp = model_with_structured_output.invoke("今天猪肉价格")

    model_with_structured_output = google_common_llm.with_structured_output(TypeDictMenu)
    resp = model_with_structured_output.invoke("今天菜单上的食物有哪些？")

    print(f"type: {type(resp)} content: {resp}")

def jsonschema_output():
    model_with_structured_output = google_common_llm.with_structured_output(get_jsonschema())
    resp = model_with_structured_output.invoke("今天菜单上的食物有哪些？")

    print(f"type: {type(resp)} content: {resp}")

    # 验证返回的对象是不是符合JSONSchema
    import jsonschema
    error = jsonschema.validate(instance=resp, schema=get_jsonschema()) # error为空则正常 反之不正常

def parser_reason_output():
    """
    解析模型推理输出
    :return:
    """
    """
    定义推理模型输出
    # 定义结构(已在demo.struction_model中定义)
    # 设置提示词
    # 创建链
    # 调用（返回字典）
    """
    prompt = ChatPromptTemplate.from_template("""
    回答用户问题。
    问题：{question}
    你必须始终输出一个包含food_name(食物名称)和food_price(食物价格)的JSON对象
    """)
    chain = prompt | deepseek_reason_llm | JsonOutputParser(pydantic_object=Food)

    response = chain.invoke({"question": "今天猪肉价格"})
    print(response)

"""
LLM、工具调用与 Agent 的区别
在进入代码之前，我们需要理清这三者的边界，这是理解Agent开发的基础：
纯 LLM (大语言模型)：“只有大脑，没有手脚”。它只能根据你输入的文本生成回复。不知道最新天气，也无法查询数据库，一切依赖于它训练时的知识。
LLM 工具调用 (Tool Calling)：“大脑给出指令，人类代为执行”。大模型通过学习识别你的意图，判断出“这里需要调用天气API”，并按标准格式输出工具名称和参数（如 {"name": "get_weather", "args": {"location": "北京"}}）。但模型本身不执行工具，需要代码拦截这个输出，手动运行工具代码。
Agent (智能体)：“大脑 + 手脚 + 循环思考”。Agent 包含了一个死循环（ReAct 机制）。模型决定调用工具 -> Agent框架代为执行工具 -> 将结果返回给模型 -> 模型观察结果并决定下一步 -> 直到得出最终结论。它是完全自治的。
"""