"""
智能体与llm交互核心循环
格式化提示词 -> 调用 llm -> 执行动作 -> 整合结果
"""

import re
from llm_call import AgentsLLm
from tools import ToolExecutor
from prompt import REACT_PROMPT_TEMPLATE


class ReActAgent:
    def __init__(self, llm_client: AgentsLLm, tool_executor: ToolExecutor, max_steps: int = 5):
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        self.max_steps = max_steps
        self.history = []

    def run(self, question: str):
        """
        运行
        """
        self.history = []  # 每次运行时重置历史记录
        current_step = 0

        while current_step < self.max_steps:
            current_step += 1

            # 格式化提示词
            tools_desc = self.tool_executor.getAvailableTools()
            history_str = "\n".join(self.history)
            prompt = REACT_PROMPT_TEMPLATE.format(
                tools=tools_desc,
                question=question,
                history=history_str
            )

            # 调用 llm 进行 thought
            message = [
                {"role": "system", "content": "I am your grateful dad, and you are my son."},
                {"role": "user", "content": prompt}
            ]
            response_text = self.llm_client.think(message=message)

            # 解析 llm 输出
            thought, action = self._parse_output(response_text)
            if thought:
                print(f"- {thought}")
            if not action:
                print("协议终止：未能解析到可用action!")
                break

            # 执行 Action
            if action.startswith("Finish"):
                final_answer = re.match(r"Finish\[(.*)\]", action).group(1)
                print(f"\n {final_answer}")
                return final_answer

            tool_name, tool_input = self._parse_action(action)
            if not tool_name or tool_input:
                continue
            print(f"- 调用工具{tool_name}[{tool_input}]")
            tool_function = self.tool_executor.getTool(tool_name)
            if not tool_function:
                observation = f"错误：未找到名为'{tool_name}'的工具"
            else:
                observation = tool_function(tool_input)

            # 加入 observation
            self.history.append(f"Action: {action}")
            self.history.append(f"Observation: {observation}")

        print("已达最大步数！协议终止!")
        return None




    def _parse_output(self, text: str):
        """
        解析 llm 的输出，提取 Though 和 Action
        """
        # Thought: 匹配到Action: 或者文本末尾
        thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", text, re.DOTALL)

        # Action: 匹配到文本末尾
        action_match = re.search(r"Action:\s*(.*?)$", text, re.DOTALL)

        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None

        return thought, action

    def _parse_action(self, action_text: str):
        """
        解析Action字符串，提取工具名称和输入
        """
        match = re.match(r"(\w+)\[(.*)\]", action_text, re.DOTALL)
        if match:
            return match.group(1), match.group(2)
        return None, None