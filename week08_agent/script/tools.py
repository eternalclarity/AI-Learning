"""
工具定义与实现
"""
import os
from dotenv import load_dotenv
from serpapi import SerpApiClient
from typing import Dict, Any


load_dotenv()

class ToolExecutor:
    """
    工具管理器，负责注册和调度工具
    """

    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}

    def registerTool(self, name: str, description: str, func: callable):     # 参数 func 应该是一个可调用对象（Callable），通常就是一个函数
        """
        向工具箱中注册一个新工具
        """

        if name in self.tools:
            print(f"工具 {name} 已存在！")
        self.tools[name] = {"description": description, "func": func}

    def getTool(self, name: str) -> callable:
        """
        根据名称获取一个工具的执行函数
        """

        return self.tools.get(name, {}).get("func")

    def getAvailableTools(self) -> str:
        """
        获取所有可用工具的格式化描述字符串
        """
        return "\n".join([
            f"-{name}: {info['description']}"
            for name, info in self.tools.items()
        ])

def search(query: str) -> str:
    """
    基于SerpApi的网页搜索引擎工具，通过 API 提供结构化的Google搜索结构
    """

    try:
        api_key = os.getenv("SERPAPI_API_KEY")
        if not api_key:
            return "serpApi key 未提供！"

        params = {
            "engine": "google",
            "q": query,
            "api_key": api_key,
            "gl": "cn",
            "hl": "zh-cn"
        }

        client = SerpApiClient(params)
        results = client.get_dict()

        # 解析
        if "answer_box_list" in results:
            return "\n".join(results["answer_box_list"])
        if "answer_box" in results and "answer" in results["answer_box"]:
            return results["answer_box"]["answer"]
        if "knowledge_graph" in results and "description" in results["knowledge_graph"]:
            return results["knowledge_graph"]["description"]
        if "organic_results" in results and results["organic_results"]:
            # 如果没有直接答案,则返回前三个有机结果的摘要
            snippets = [
                f"[{i + 1}] {res.get('title', '')}\n{res.get('snippet', '')}"
                for i, res in enumerate(results["organic_results"][:3])
            ]
            return "\n\n".join(snippets)
        return f"未找到关于 '{query}' 的信息。"

    except Exception as e:
        print(f"搜索时发生错误：{e}")


def main():
    "测试 工具注册与调用"

    toolExecutor = ToolExecutor()

    description = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的  信息时,应使用此工具。"
    toolExecutor.registerTool("search", description, search)

    tool_name = "search"
    tool_input = input(f"q:")
    tool_function = toolExecutor.getTool(tool_name)
    observation = tool_function(tool_input)
    print(observation)

if __name__ == "__main__":
    main()
