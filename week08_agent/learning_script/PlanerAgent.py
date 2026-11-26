import ast

from llm_call import AgentsLLm
from prompt import PLANNER_PROMPT_TEMPLATE

class planner:
    def __init__(self, llm_client: AgentsLLm):
        self.llm_client = llm_client

    def plan(self, q: str) -> list[str]:
        """
        根据用户问题生成一个行动计划
        """
        prompt = PLANNER_PROMPT_TEMPLATE.format(question=q)

        # 为了生成计划，构建一个简单的消息列表
        message = [{"role": "user", "content": prompt}]

        # 使用流式输出来获得完整的计划
        response_text = self.llm_client.think(message=message) or ""

        print(f"计划协议:\n{response_text}")

        # 解析LLM输出的列表字符串
        try:
            # 提取 ```python 和 ``` 之间的内容
            plan_str = response_text.split("```python")[1].split("```")[0].strip()

            # 将 列表字符串 安全地 转换为 Python 列表
            plan = ast.literal_eval(plan_str)

            return plan if isinstance(plan, list) else []

        except (ValueError, SyntaxError, IndexError) as e:
            print(f"解析计划时出错: {e}")
            print(f"原始响应: {response_text}")
            return []

        except Exception as e:
            print(f" 解析计划时发生未知错误: {e}")
            return []
