"""
游戏主流程
"""

import os
import random
import asyncio

from dotenv import load_dotenv

from agentscope.agent import ReActAgent         # 创建智能体
from agentscope.model import OpenAIChatModel    # 封装大模型调用
from agentscope.formatter import OpenAIChatFormatter    # 把 内部 Msg 消息 转成 Openai 接口要求的消息格式

from agentscope.pipeline import (
    MsgHub,                                     # 建立消息通信频道
    sequential_pipeline,                        # 编排多个智能体执行任务
    fanout_pipeline
)


from roles import GameRoles
from prompt import Prompt
from output import *
from utils import *

load_dotenv()

class Game:
    def __init__(self):
        # 全部玩家
        self.players: dict[str, ReActAgent] = {}

        # 玩家与游戏身份映射
        self.roles: dict[str, str] = {}

        # 当前存活的玩家
        self.alive_players: list[ReActAgent] = []

        # 各种游戏角色
        self.werewolves: list[ReActAgent] = []
        self.seer: list[ReActAgent] = []
        self.witch: list[ReActAgent] = []
        self.hunter: list[ReActAgent] = []
        self.villagers: list[ReActAgent] = []

        # 游戏主持人
        self.moderator = GameModerator()

        # 女巫的药品状态
        self.witch_has_antidote = True
        self.witch_has_poison = True

    async def create_player(self, role: str, character: str) -> ReActAgent:
        agent = ReActAgent(
            name=character,
            sys_prompt=Prompt.get_role_prompt(role, character),
            model=OpenAIChatModel(
                model_name=os.environ["LLM_MODEL_ID"],
                api_key=os.environ["LLM_API_KEY"],
                client_args={
                    "base_url": os.environ["LLM_API_BASE_URL"],
                },
                stream=False
            ),
            formatter=OpenAIChatFormatter()
        )

        # 记录身份信息
        self.roles[character] = role

        # 主持人生成身份确认消息
        msg = await self.moderator.announce(
            f"{character}, 你的游戏身份是{role}",
        )

        # 仅发送给当前玩家
        await agent.observe(msg)    # 接收消息并将它存入短时记忆，不立即调用llm回答

        self.players[character] = agent

        return agent