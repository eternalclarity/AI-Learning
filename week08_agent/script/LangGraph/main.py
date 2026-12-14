"""
基于 LangGraph 构建的智能联网助手

工作流程：
1. 理解用户意图并生成搜索关键词
2. 调用 Tavily API 搜索相关信息
3. 调用 LLM 生成最终回答
"""

import os
import asyncio

from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage
)

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver

from tavily import  TavilyClient

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL_ID", "gpt-4o-mini"),
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
    temperature=0.7     # 控制 LLM 生成文本时的随机性
)

tavily_client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

# 定义全局状态 State
# TypedDict: 类似于 Java 中定义一个数据实体的字段结构，不过 TypedDict 在运行时仍然是普通字典，不会自动进行字段类型校验
class SearchState(TypedDict):
    # 消息历史
    # list: 字段类型
    # add_message: reducer（归并函数），告诉 LangGraph：节点返回这个字段的新值时，不要覆盖，而是合并到旧值里
    # Annotated[类型, 元数据] 是 Python 标准库的写法，用来给类型附加额外信息，LangGraph 会读取这个元数据来决定更新规则
    message: Annotated[list, add_messages]

    user_query: str     # 用户需求分析结果

    search_query: str   # 优化后的搜索关键词

    search_results: str  # 联网搜索结果

    final_answer: str   # 最终回答

    step: str           # 当前执行阶段


def understand_query_node(state: SearchState) -> dict:
    """
     编写 Understand 理解节点
    负责将用户输入转换成更加适合搜索引擎的查询语句
   """

    # 获取最近一条用户消息
    user_message = ""

    for msg in reversed(state["message"]):
        if isinstance(msg, HumanMessage):
            user_message = msg.content
            break

    # 构建提示词
    understand_prompt = f"""
     请分析以下用户问题：

    {user_message}

    完成两个任务：
    1. 总结用户的查询意图
    2. 生成适合搜索引擎的精准关键词

    输出格式：
    理解：[用户需求总结]
    搜索词：[搜索关键词]
    """

    # 调用大模型
    response = llm.invoke([
        SystemMessage(content=understand_prompt)
    ])

    response_text = response.content

    # 默认使用用户原始问题作为搜索词
    search_query = user_message

    # 提取优化后的搜索关键词
    if "搜索词：" in response_text:
        search_query = response_text.split("搜索词：", 1)[1].strip()

    elif "搜索关键词：" in response_text:
        search_query = response_text.split("搜索关键词：", 1)[1].strip()

    # 返回需要更新的状态字段
    return{
        "user_query": response_text,
        "search_query": search_query,
        "step": "understood"
    }

def tavily_search_node(state: SearchState) -> dict:
    """
    编写 Search 搜索节点
    调用 Tavily API 搜索相关信息
    """

    search_query = state["search_query"]

    try:
        print(f"正在搜索：{search_query}")

        # 调用 Tavily 搜索引擎
        response = tavily_client.search(
            query=search_query,
            search_depth="basic",
            include_answer=True,
            include_raw_content=False,
            max_results=5
        )

        search_results = ""

        # 获取 Tavily 生成的综合答案
        if response.get("answer"):
            search_results += (
                f"综合答案：\n{response['answer']}\n\n"
            )

        # 提取前三条网页搜索结果
        for i, result in enumerate(
            response.get("results", [])[:3], 1
        ):
            title = result.get("title", "")
            content = result.get("content", "")
            url = result.get("url", "")

            search_results += (
                f"{i}. {title}\n"
                f"{content}\n"
                f"来源：{url}\n\n"
            )

        # 搜索结果为空
        if not search_results:
            search_results = "没有找到相关信息。"

        return {
            "search_results": search_results,
            "step": "searched",
            "messages": [
                AIMessage(content="搜索完成，正在整理答案。")
            ]
        }

    except Exception as e:

        return {
            "search_results": f"搜索失败：{e}",
            "step": "search_failed",
            "messages": [
                AIMessage(content="搜索失败，将基于已有知识回答。")
            ]
        }

def generate_answer_node(state: SearchState) -> dict:
    """
    编写 Answer 回答节点
    根据搜索结果生成最终回答
    """

    # 判断搜索是否失败
    if state["step"] == "search_failed":
        answer_prompt = f"""
        搜索服务暂时不可用。

        用户问题：
        {state['user_query']}

        请基于已有知识回答，并明确说明
        本次回答没有经过实时网络搜索验证。
        """
    else:

        answer_prompt = f"""
          请根据以下信息回答用户问题。

          用户需求：
          {state['user_query']}

          搜索结果：
          {state['search_results']}

          要求：
          1. 回答准确、完整。
          2. 引用相关信息的来源。
          3. 回答结构清晰。
          4. 如果信息不足，请明确说明。
          """
    # 调用llm 进行回答
    response = llm.invoke([
        SystemMessage(content=answer_prompt)
    ])

    return {
        "final_answer": response.content,
        "step": "completed",
        "messages": [
            AIMessage(content=response.content)
        ]
    }


def create_search_assistant():
    """
     构建智能搜索助手工作流
     START → understand → search → answer → END
     """

    # 1. 创建状态图, 并指定整个图使用 SearchState 作为共享状态结构
    workflow = StateGraph(SearchState)

    # 2. 注册节点
    workflow.add_node("understand", understand_query_node)
    workflow.add_node("search", tavily_search_node)
    workflow.add_node("answer", generate_answer_node)

    # 3. 添加边，定义节点执行顺序
    workflow.add_edge(START, "understand")
    workflow.add_edge("understand", "search")
    workflow.add_edge("search", "answer")
    workflow.add_edge("answer", END)

    # 4. 创建内存检查点保存器， 用于保存工作流执行过程中的状态
    memory = InMemorySaver()

    # 5. 编译工作流，将定义好的状态、节点和边编译为可执行的工作流应用
    app = workflow.compile(checkpointer=memory)

    return app

async def main():
    app = create_search_assistant()

    print(app.get_graph().draw_mermaid())

    print("智能搜索助手启动！")
    print("输入 quit 退出程序。\n")

    session_count = 0

    while True:
        # 获取用户输入
        user_input = input("请输入您的问题：").strip()

        # 判断是否退出
        if user_input.lower() in ["quit", "exit", "q", "退出"]:
            break

        if not user_input:
            continue

        session_count += 1

        # 配置会话 ID
        config = {
            "configurable": {
                "thread_id": f"search-session-{session_count}"
            }
        }

        # 初始化状态
        initial_state = {
            "message":[
                HumanMessage(content=user_input)
            ],
            "user_query": "",
            "search_query": "",
            "search_results": "",
            "final_answer": "",
            "step": "start"
        }

        try:
            # 流式执行工作流
            # async for 用来遍历异步生成器：每取下一个元素时可以 await 等待，等待期间不会卡住整个程序
            # astream 是每跑完一个节点就立刻产出一次结果，所以你能实时看到"理解 → 搜索 → 回答"的进度，而不是干等
            async for output in app.astream(
                initial_state,
                config=config,
                stream_mode="updates"
            ):
                # 遍历节点及其输出
                # output :{"understand": {"user_query": "...", "search_query": "...", "messages": [AIMessage("理解结果...")]}}
                # dict 的 .items() 会返回 [(key1, value1), ...]
                for node_name, node_output in output.items():

                    # 取出新增消息
                    messages = node_output.get("messages", [])
                    if not messages:
                        continue
                    latest_message = messages=[-1]

                    # 按节点名分别打印
                    if node_name == "understand":
                        print(
                            f"\n理解阶段：{latest_message.content}"
                        )

                    elif node_name == "search":
                        print(
                            f"\n搜索阶段：{latest_message.content}"
                        )

                    elif node_name == "answer":
                        print(
                            f"\n最终回答：\n{latest_message.content}"
                        )

                    print("\n" + "=" * 60 + "\n")

        except Exception as e:
            print(f"执行出错: {e}")


if __name__ == "__main__":
    asyncio.run(main())