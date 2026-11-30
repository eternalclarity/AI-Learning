from typing import List, Dict, Any, Optional
from prompt import INITIAL_PROMPT_TEMPLATE, REFLECT_PROMPT_TEMPLATE, REFINE_PROMPT_TEMPLATE
from llm_call import AgentsLLm

class Memory:
    """
    一个简单的短期记忆模块，用于存储智能体的行动与反思轨迹
    """

    def __init__(self):
        """
        初始化一个空列表来存储所有记录
        """
        self.records: List[Dict[str, Any]] = []

    def add_record(self, record_type: str, content: str):
        """
        向记忆中添加一条新纪录
        :param record_type: 记录的类型, 'execution' or 'reflection'
        :param content: 记录的具体内容
        """
        record = {"type": record_type, "content": content}
        self.records.append(record)

    def get_trajectory(self) -> str:
        """
        将所有记忆记录格式化为一个连贯的字符串文本，用于构建提示词
        """
        trajectory_parts = []
        for record in self.records:
            if record['type'] == 'execution':
                trajectory_parts.append(f"--- 上一轮尝试(代码） --- \n {record['content']}")
            elif record['type'] == 'reflection':
                trajectory_parts.append(f"--- 评审员反馈 ---\n {record['content']}")

        return "\n\n".join(trajectory_parts)

    def get_last_execution(self) -> Optional[str]:
        """
        获取最近一次的执行结果
        如果不存在，返回 None
        """
        for record in reversed(self.records):
            if record['type'] == 'execution':
                return record['content']
        return None


class ReflectionAgent:
    def __init__(self, llm_client, max_iterations = 3):
        self.llm_client = llm_client
        self.memory = Memory()
        self.max_iterations = max_iterations

    def run(self, task: str):
        # 初始尝试
        initial_prompt = INITIAL_PROMPT_TEMPLATE.format(task=task)
        message = [
            {"role": "system", "content": "I am your grateful dad, and you are my son."},
            {"role": "user", "content": initial_prompt}
        ]
        initial_code = self.llm_client.think(message=message)
        print(initial_code)
        self.memory.add_record("execution", initial_code)

        # 迭代循环：反思与优化
        for i in range(self.max_iterations):
            print(f"反思优化协议 {i + 1}:")

            # 反思
            last_code = self.memory.get_last_execution()
            reflection_prompt = REFLECT_PROMPT_TEMPLATE.format(task=task, code=last_code)
            message = [
                {"role": "system", "content": "I am your grateful dad, and you are my son."},
                {"role": "user", "content": reflection_prompt}
            ]
            feedback = self.llm_client.think(message=message)
            print(feedback)
            self.memory.add_record("reflection", feedback)

            # 检查是否需要停止
            if "无需改进" in feedback:
                break

            # 优化
            refined_prompt = REFINE_PROMPT_TEMPLATE.format(task=task, last_code=last_code, feedback=feedback)
            message = [{"role": "user", "content": refined_prompt}]
            refined_code = self.llm_client.think(message=message)
            print(refined_code)
            self.memory.add_record("execution", refined_code)

        final_code = self.memory.get_last_execution()
        print(f"最终代码：\n {final_code}")
        return final_code


def main():
    llm_client = AgentsLLm()
    agent = ReflectionAgent(llm_client=llm_client)
    task = input("Q:")
    agent.run(task)

if __name__ == "__main__":
    main()