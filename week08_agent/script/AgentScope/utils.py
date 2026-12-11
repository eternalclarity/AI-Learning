"""
工具
"""

from collections import Counter
from agentscope.agent import AgentBase
from agentscope.message import Msg

MAX_GAME_ROUND = 10
MAX_DISCUSSION_ROUND = 3


def format_player_list(players: list[AgentBase]) -> str:
    """ 将玩家对象列表转换为姓名字符串 """
    return  ",".join(player.name for player in players)


def majority_vote(votes: dict) -> tuple:  # votes = {玩家：投给谁} -> tuple(得票最多的玩家, 票数)
    """ 统计投票最多的玩家 """

    # 过滤弃票
    valid_votes = [
        target for target in votes.values()
        if target is not None  # None 表示弃权
    ]

    if not valid_votes:
        return None, 0

    counter = Counter(valid_votes)  # list -> dict/tuple list

    return counter.most_common(1)[0]  # most_common(1) 返回票数最高的1个元素tuple，[0]取出这个tuple


def check_winner(alive_players: list[AgentBase], roles: dict[str, str]):
    """判断游戏是否结束 """

    alive_roles = [
        roles[player.name]
        for player in alive_players
    ]

    wolf_count = alive_roles.count("狼人")

    good_count = len(alive_roles) - wolf_count

    if wolf_count == 0:
        return "好人阵营胜利"
    if wolf_count >= good_count:
        return "狼人阵营胜利"

    return None


class GameModerator(AgentBase):
    """ 游戏主持人，负责创建和发布消息 """

    def __init__(self):
        super().__init__()

        self.name = "游戏主持人"
        self.game_log = []

    async def announce(self, content: str) -> Msg:
        msg = Msg(
            name=self.name,
            content=content,
            role="system"
        )

        self.game_log.append(content)

        await self.print(msg)  # 按 name: content 的格式 显示消息

        return msg

