"""
封装 llm 客户端类
"""
import os
from openai import OpenAI
from dotenv import load_dotenv
from typing import List, Dict

# 会从调用它的脚本所在目录开始，逐级向父目录查找 .env，加载找到的第一个
load_dotenv()

class AgentsLLm:
    """
    调用兼容Openai接口的服务，并默认使用流式响应
    """

    def __init__(self, model: str = None, apikey: str = None, baseUrl: str = None, timeout: int = None):
        """
        初始化客户端
        """

        self.model = model or os.getenv("LLM_MODEL_ID")
        apikey = apikey or os.getenv("LLM_API_KEY")
        baseUrl = baseUrl or os.getenv("LLM_BASE_URL")
        timeout = timeout or int(os.getenv("LLM_TIMEOUT", 60))

        if not all([self.model, apikey, baseUrl]):
            raise ValueError("模型ID, API 密钥和地址未提供!")

        self.client = OpenAI(api_key=apikey, base_url=baseUrl, timeout=timeout)

    def think(self, message: List[Dict[str, str]], temperature: float = 0) -> str:
        """
        调用llm 思考，并返回其相应
        """

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=message,
                temperature=temperature,    # 控制模型生成内容的随机程度
                stream=True,
            )

            # 处理流式响应
            collected_content = []  # 创建一个空列表，用来保存每次收到的文本片段
            # 不断从流式响应 response 中取出数据块，每次取出的数据块叫 chunk
            for chunk in response:
                content = chunk.choices[0].delta.content or "" # 取出当前数据块里新增的文本
                print(content, end="", flush=True) # 把当前文本打印到终端, flush=True：立即刷新输出缓冲区，让文字及时显示
                collected_content.append(content)
            print() # 流式输出后换行
            return "".join(collected_content)

        except Exception as e:
            print(f"调用 llm 发生错误 :{e}")

def main():
    """
    客户端使用示例
    """
    try:
        llmClient = AgentsLLm()

        query = input("Q:")

        message = [
            {"role": "system", "content": "I am your grateful dad, and you are my son."},
            {"role": "user", "content": f"{query}"}
        ]

        response = llmClient.think(message)

    except ValueError as e:
        print(e)


if __name__ == "__main__":
    main()