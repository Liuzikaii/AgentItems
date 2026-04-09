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

"""
大模型调用单/多工具步骤 (Tool Calling)
"""
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage


# 1. 定义工具（单个或多个）
@tool
def get_weather(location: str) -> str:
    """获取指定位置的天气信息"""
    # 模拟真实API调用
    return f"{location}天气晴朗，温度25摄氏度"


@tool
def get_current_time() -> str:
    """获取当前的系统时间"""
    import time
    return time.strftime("%Y-%m-%d %H:%M:%S")


def tool_calling_demo():
    # 初始化模型 (这里以OpenAI接口规范为例，可替换为Google/DeepSeek等)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # 2. 将多个工具绑定到模型
    tools = [get_weather, get_current_time]
    llm_with_tools = llm.bind_tools(tools)

    # 3. 调用模型
    messages = [HumanMessage(content="北京天气怎么样？现在几点了？")]
    response = llm_with_tools.invoke(messages)

    # 4. 模型并未直接回答，而是输出了工具调用请求 (tool_calls)
    print("模型回复文本:", response.content)  # 通常为空
    print("工具调用请求:", response.tool_calls)

    # 开发者在此处需要手动遍历 response.tool_calls 并执行函数（这就是单纯 Tool Calling 的终点）

"""
Agent 的原理代码实战
Agent 的本质是一个 While 循环。下面的代码剥离了复杂的 AgentExecutor 封装，用最原生的代码展示 Agent 的 ReAct (Reason + Act) 原理：
"""
from langchain_core.messages import HumanMessage, ToolMessage

def agent_principle_demo():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    tools = [get_weather]
    llm_with_tools = llm.bind_tools(tools)

    # 构建工具映射字典，方便根据名字调用
    tool_map = {tool.name: tool for tool in tools}

    # 初始对话列表
    messages = [HumanMessage(content="请帮我查一下北京的天气。")]

    # Agent 核心循环 (模拟)
    max_iterations = 5
    for i in range(max_iterations):
        print(f"\n--- 第 {i + 1} 轮思考 ---")
        # 1. 模型思考与决策 (Reason)
        response = llm_with_tools.invoke(messages)
        messages.append(response)  # 将模型的回复加入历史

        # 2. 判断是否需要调用工具
        if not response.tool_calls:
            print("任务完成，最终答案：", response.content)
            break

        # 3. 执行工具 (Act)
        for tool_call in response.tool_calls:
            print(f"-> 决定调用工具: {tool_call['name']}, 参数: {tool_call['args']}")

            # 获取对应的工具函数并执行
            selected_tool = tool_map[tool_call['name']]
            tool_result = selected_tool.invoke(tool_call['args'])
            print(f"-> 工具执行结果: {tool_result}")

            # 4. 将工具结果打包成 ToolMessage，喂回给模型 (Observation)
            tool_msg = ToolMessage(
                content=str(tool_result),
                tool_call_id=tool_call['id']
            )
            messages.append(tool_msg)

    # 提示：如果是LangChain标准写法，会使用 create_tool_calling_agent 和 AgentExecutor 来自动化上述循环。

"""
Models 重点回顾：调用方式与结构化输出
梳理了模型调用的三种主要方式，以及结构化输出的实现。
"""
from langchain_core.messages import SystemMessage, HumanMessage


def model_invoke_ways(llm):
    # 1. 基础调用 (Invoke)
    print("--- Invoke ---")
    resp = llm.invoke([
        SystemMessage(content="你是一个幽默的助手。"),
        HumanMessage(content="介绍一下你自己")
    ])
    print(resp.content)

    # 2. 流式输出 (Stream)
    print("\n--- Stream ---")
    for chunk in llm.stream("写一首关于天空的短诗"):
        print(chunk.content, end="", flush=True)

    # 3. 批量调用 (Batch)
    print("\n\n--- Batch ---")
    resp_batch = llm.batch(["1+1等于几？", "2+2等于几？"])
    for idx, resp in enumerate(resp_batch):
        print(f"问题{idx + 1}答案: {resp.content}")


# ----------------- 结构化输出 -----------------
from pydantic import BaseModel, Field


class Menu(BaseModel):
    food_name: str = Field(description="食物的名称")
    food_price: float = Field(description="食物的价格")


def model_structured_output(llm):
    # 强制模型输出符合 Pydantic 类的 JSON 数据结构
    # 底层原理：通常利用了模型的 Function Calling 或 JSON Mode 能力
    structured_llm = llm.with_structured_output(Menu)

    response = structured_llm.invoke("今天菜单上的食物有红烧肉，大概45元一份。")
    print("\n--- 结构化输出 (Pydantic) ---")
    print(f"数据类型: {type(response)}")  # <class '__main__.Menu'>
    print(f"解析结果: {response.food_name} - {response.food_price}元")

"""
Reasoning (推理) 模型实战
以 DeepSeek-R1、OpenAI o1 为代表的推理模型，其特点是在输出最终答案前，
会进行一段“隐式思考”或生成一段“思维链内容（Reasoning Content / CoT）”。
对于不支持原生 Tool Calling 的推理模型，我们通常结合提示词工程和 JsonOutputParser 来强制其输出特定格式。
"""
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate


def reasoning_model_demo(reasoning_llm):
    """
    针对推理模型的链式调用与解析
    """
    # 初始化解析器，指定期望的 Pydantic 结构
    parser = JsonOutputParser(pydantic_object=Menu)

    # 构建 Prompt：必须在提示词中明确告知模型输出格式，因为传统推理模型可能不支持 with_structured_output
    prompt = ChatPromptTemplate.from_template(
        "回答用户问题。\n"
        "问题：{question}\n\n"
        "【严格要求】：你必须始终输出一个合法的 JSON 对象。\n"
        "格式说明：\n{format_instructions}"
    )

    # 将解析器的格式要求注入到 prompt 中
    prompt = prompt.partial(format_instructions=parser.get_format_instructions())

    # 组装 LCEL 链：Prompt -> 推理模型 -> JSON解析器
    chain = prompt | reasoning_llm | parser

    print("\n--- 推理模型执行 ---")
    # 最终返回的是解析好的字典结构，而不再是原始的文本字符串
    response_dict = chain.invoke({"question": "老板，今天的宫保鸡丁多少钱？好像是28块钱吧。"})

    print(f"返回类型: {type(response_dict)}")
    print(f"提取内容: {response_dict}")

    