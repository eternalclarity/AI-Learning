"""
游戏主流程
"""

import os
import random
import asyncio

from dotenv import load_dotenv

from agentscope.agent import ReActAgent  # 创建智能体
from agentscope.model import OpenAIChatModel  # 封装大模型调用
from agentscope.formatter import OpenAIChatFormatter  # 把 内部 Msg 消息 转成 Openai 接口要求的消息格式

from agentscope.pipeline import (
    MsgHub,  # 建立消息通信频道
    sequential_pipeline,  # 编排多个智能体执行任务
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
                    "base_url": os.environ["LLM_BASE_URL"],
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
        await agent.observe(msg)  # 接收消息并将它存入短时记忆，不立即调用llm回答，而 agent(msg) 接收消息并触发智能体的响应流程，通常会调用大模型进行推理

        self.players[character] = agent

        return agent

    async def setup_game(self, player_count: int = 6):
        roles = GameRoles.get_standard_setup(player_count)

        characters = random.sample(
            list(GameRoles.CHARACTER_TRAITS.keys()),
            player_count
        )

        for role, character in zip(roles, characters):
            agent = await self.create_player(role, character)
            self.alive_players.append(agent)

            if role == "狼人":
                self.werewolves.append(agent)
            elif role == "预言家":
                self.seer.append(agent)

            elif role == "女巫":
                self.witch.append(agent)

            elif role == "猎人":
                self.hunter.append(agent)

            else:
                self.villagers.append(agent)

        msg = await self.moderator.announce(
            f"游戏开始！玩家："
            f"{format_player_list(self.alive_players)}"
        )

        # 将公开信息发送给所有玩家
        for player in self.alive_players:
            await player.observe(msg)

    async def werewolf_phase(self, round_num: int):
        """ 狼人夜间行动阶段 """

        if not self.werewolves:
            return None

        # 合法的目标是存活的并且非狼人玩家
        wolf_names = {wolf.name for wolf in self.werewolves}
        valid_target = [
            player.name
            for player in self.alive_players
            if player.name not in wolf_names
        ]
        if not valid_target:
            return None

        # 建立狼人专属通信频道
        # async with 退出时自动清理会话
        async with MsgHub(
                participants=self.werewolves,
                enable_auto_broadcast=True,  # 群里任何一个成员发言后，消息会自动广播给其他成员，不用手动传递
                announcement=await self.moderator.announce(  # 进入频道时先发给所有成员的开场消息
                    f"第 {round_num} 夜, 狼人请睁眼"
                    f"狼人队友:{format_player_list(self.werewolves)}"
                    f"合法击杀目标{','.join(valid_target)}"
                )
        ) as werewolves_hub:
            # 狼人依次讨论
            for _ in range(MAX_DISCUSSION_ROUND):
                for wolf in self.werewolves:
                    await wolf(structured_model=DiscussionModel)

            # 投票阶段关闭自动广播
            werewolves_hub.set_auto_broadcast(False)

            # 收集所有狼人的击杀决策
            kill_votes = await fanout_pipeline(  # fanout_pipeline 把同一条消息扇出给多个智能体，各自独立回复
                self.werewolves,
                msg=await self.moderator.announce("请选择今晚的击杀目标"),
                structured_model=WerewolfKillModel,
                enable_gather=True  # 表示用 asyncio.gather 并发执行，速度比串行快，各狼人之间也互不影响
            )

            votes = {}

            for wolf, vote_msg in zip(self.werewolves, kill_votes):
                metadata = getattr(vote_msg, "metadata", None) or {}
                target = metadata.get("target")

                votes[wolf.name] = target if target in valid_target else None

            killed_player, _ = majority_vote(votes)

            return killed_player

    async def seer_phase(self):
        """ 预言家行动阶段 """

        if not self.seer:
            return

        seer_agent = self.seer[0]

        # 排除预言家自己
        targets = [
            p for p in self.alive_players
            if p.name != seer_agent.name
        ]

        if not targets:
            return

        msg = await self.moderator.announce("预言家请睁眼，选择一名查验对象")

        response = await seer_agent(msg, structured_model=get_seer_model(targets))

        metadata = getattr(response, "metadata", None) or {}

        target = metadata.get("target")
        if target not in [p.name for p in targets]:
            return

        # 从主持人保存的真实身份中查询
        role = self.roles[target]
        result = "狼人" if role == "狼人" else "好人"

        # 只将查验结果告诉预言家
        await seer_agent.observe(
            await self.moderator.announce(f"查验结果: {target} 是 {result}.")
        )

    async def witch_phase(self, killed_player):
        """ 女巫行动阶段 """

        if not self.witch:
            return

        witch_agent = self.witch[0]

        msg = await self.moderator.announce(
            f"今晚被狼人击杀的额玩家：{killed_player}."
            f"剩余解药:{self.witch_has_antidote}."
            f"剩余毒药:{self.witch_has_poison}."
            f"存活玩家:{format_player_list(self.alive_players)}"
        )

        response = await witch_agent(msg, structured_model=WitchActionModel)

        metadata = getattr(response, "metadata", None) or {}
        final_killed = killed_player

        poisoned_player = None

        # 使用解药
        if metadata.get("use_antidote") and self.witch_has_antidote and killed_player:
            final_killed = None
            self.witch_has_antidote = False

            await witch_agent.observe(
                await self.moderator.announce(f"你使用解药救了{killed_player}.")
            )

        # 使用毒药
        target = metadata.get("target_name")
        if metadata.get("use_poison") and self.witch_has_poison and target in [p.name for p in
                                                                               self.alive_players] and target != killed_player:
            poisoned_player = target
            self.witch_has_poison = False
            await witch_agent.observe(
                await self.moderator.announce(f"你对{target}使用了毒药.")
            )

        return final_killed, poisoned_player

    async def day_phase(self, round_num: int):
        """ 白天讨论阶段"""

        async with MsgHub(
                participants=self.alive_players,
                enable_auto_broadcast=True,
                announcement=await self.moderator.announce(
                    f"第{round_num}天天亮了."
                    f"存活玩家："
                    f"{format_player_list(self.alive_players)}."
                    f"请分析局势并依次发言."
                )
        ) as all_hub:
            # 所有玩家依次发言
            for player in self.alive_players:
                await player()

            # 关闭投票结果的自动广播
            all_hub.set_auto_broadcast(False)

            # 并发收集投票结果
            vote_msgs = await fanout_pipeline(
                self.alive_players,
                msg=await self.moderator.announce("请投票选择要淘汰的玩家"),
                structured_model=get_vote_model(self.alive_players),
                enable_gather=True
            )

            votes = {}

            alive_names = {p.name for p in self.alive_players}

            for player, vote_msg in zip(self.alive_players, vote_msgs):
                metadata = getattr(vote_msg, "metadata", None) or {}
                target = metadata.get("target")

                votes[player.name] = target if target in alive_names else None

            voted_out, vote_count = majority_vote(votes)

            await self.moderator.announce(
                f"{voted_out} 以 {vote_count} 票被淘汰."
                if voted_out else "没有有效投票."
            )

            return voted_out

    async def hunter_phase(self, voted_out):
        """ 猎人行动阶段 """

        if not self.hunter:
            return None
        hunter = self.hunter[0]
        if hunter.name != voted_out:
            return None

        targets = [
            p for p in self.alive_players
            if p.name != hunter.name
        ]
        if not targets:
            return None

        response = await hunter(
            await self.moderator.announce("你已被淘汰，是否发动猎人技能?"),
            structured_model=get_hunter_model(targets)
        )
        metadata = getattr(response, "metadata", None) or {}
        target = metadata.get("target")
        if metadata.get("shoot") and target in [p.name for p in targets]:
            return target
        return None

    def update_alive_players(self, dead_players):
        """ 更新存活玩家 """

        dead_names = set(dead_players)
        for attr in [
            "alive_players",
            "werewolves",
            "seer",
            "witch",
            "hunter",
            "villagers"
        ]:
            players = getattr(self, attr)
            remaining = [
                p for p in players
                if p.name not in dead_names
            ]
            setattr(self, attr, remaining)

    async def public_announce(self, content: str):
        """ 编写公开消息方法 (死亡公告，投票结果信息）"""
        msg = await self.moderator.announce(content)

        for player in self.alive_players:
            await player.observe(msg)

    async def run_game(self, player_count: int = 6):

        await self.setup_game(player_count)
        for round_num in range(1, MAX_DISCUSSION_ROUND + 1):
            print(f"\n --- 第{round_num}轮游戏 ---")

            # 夜晚阶段
            kill_player = await self.werewolf_phase(round_num)
            await self.seer_phase()
            final_killed, poisoned_player = await self.witch_phase(kill_player)
            night_deaths = [
                p for p in [final_killed, poisoned_player]
                if p is not None
            ]

            self.update_alive_players(night_deaths)
            await self.public_announce(
                f"昨夜死亡玩家:{','.join(night_deaths)}"
                if night_deaths else "昨夜平安无事"
            )

            # 检查胜负
            winner = check_winner(self.alive_players, self.roles)
            if winner:
                await self.public_announce(winner)
                return

            # 白天阶段
            voted_out = await self.day_phase(round_num)
            hunter_target = await self.hunter_phase(voted_out)
            day_deaths = [
                p for p in [voted_out, hunter_target]
                if p is not None
            ]

            self.update_alive_players(day_deaths)
            await self.public_announce(
                f"白天淘汰玩家:{','.join(day_deaths)}"
                if day_deaths else "本轮无人淘汰"
            )

            # 检查胜负
            winner = check_winner(self.alive_players, self.roles)
            if winner:
                await self.public_announce(winner)
                return

        await self.public_announce(
            "达到最大游戏轮数，游戏结束"
        )

async def main():
    game = Game()
    await game.run_game(player_count=6)

if __name__ == "__main__":
   asyncio.run(main())


