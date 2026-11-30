import ast

from llm_call import AgentsLLm
from prompt import PLANNER_PROMPT_TEMPLATE, EXECUTOR_PROMPT_TEMPLATE

class planner:
    def __init__(self, llm_client: AgentsLLm):
        self.llm_client = llm_client

    def plan(self, q: str) -> list[str]:
        """
        根据用户问题生成一个行动计划
        """
        prompt = PLANNER_PROMPT_TEMPLATE.format(question=q)

        # 为了生成计划，构建一个简单的消息列表
        message = [
            {"role": "system", "content": "I am your grateful dad, and you are my son."},
            {"role": "user", "content": prompt}
        ]

        # 使用流式输出来获得完整的计划
        response_text = self.llm_client.think(message=message) or ""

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

class Executor:
    def __init__(self, llm_client: AgentsLLm):
        self.llm_client = llm_client

    def execute(self, q: str, plan: list[str]) -> str:
        """
        根据计划，逐步执行并解决问题
        """
        # 用于存储历史步骤和结果字符串
        history = ""

        for i , step in enumerate(plan):
            print(f"step {i + 1}/{len(plan)} : {step}:")

            prompt = EXECUTOR_PROMPT_TEMPLATE.format(
                question=q,
                plan=plan,
                history=history if history else "无",
                current_step=step
            )

            message = [
                {"role": "system", "content": "I am your grateful dad, and you are my son."},
                {"role": "user", "content": prompt}
            ]

            response_text = self.llm_client.think(message=message) or ""

            print(response_text)

            # 更新历史记录，为下一步做准备
            history += f"步骤 {i + 1}: {step} \n 结果： {response_text} \n"

        # 循环结束， 输出最终答案
        final_answer = response_text
        return final_answer

class PlanAndSolveAgent:
    def __init__(self, llm_client: AgentsLLm):
        """
        初始化智能体，创建 规划器 和 执行器 实例
        """
        self.llm_client = llm_client
        self.planner = planner(self.llm_client)
        self.executor = Executor(self.llm_client)

    def run(self, q: str):
        """
        运行智能体
        """
        plan = self.planner.plan(q)

        if not plan:
            print("未生成计划，协议终止!")
            return

        final_answer = self.executor.execute(q, plan)

        print(f"最终答案：\n{final_answer}")


def main():
    llm_client = AgentsLLm()
    agent = PlanAndSolveAgent(llm_client=llm_client)
    q = input("Q:")
    agent.run(q)

if __name__ == "__main__":
    main()