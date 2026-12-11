"""
结构化输出约束, Pydantic 模型，强制 LLM 按固定结构输出
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field
from agentscope.agent import AgentBase


class DiscussionModel(BaseModel):
    """狼人讨论阶段输出格式"""

    reach_agreement: bool = Field(
        description="是否已经达成一致意见"
    )

    confidence_level: int = Field(
        description="对当前判断的信心程度",
        ge=1,
        le=10
    )

    key_evidence: Optional[str] = Field(
        description="支持自己观点的关键证据",
        default=None
    )


def get_vote_model(agents: list[AgentBase]) -> type[BaseModel]:  # type[] 返回的类本身
    """ 白天投票阶段输出格式 """

    # 在函数中定义一个类并返回这个类，因为随着游戏的进行，存活玩家在不断变化
    class VoteModel(BaseModel):
        vote: Literal[
            tuple(agent.name for agent in agents)       # Literal[...] 表示 vote 的取值只能是Literal里的值
        ] = Field(
            description="要投票淘汰的玩家姓名"              # Field() 用于补充字段的描述，默认值和验证规则
        )

        reason: str = Field(
            description="投票理由"
        )

        suspicion_level: int = Field(
            description="怀疑程度",
            ge=1,
            le=10
        )

    return VoteModel


class WerewolfKillModel(BaseModel):
    """狼人杀击杀决策阶段输出格式"""
    target: str = Field(
        description="要击杀的玩家姓名"
    )

    kill_strategy: str = Field(
        description="选择该目标的原因"
    )


def get_seer_model(
        agents: list[AgentBase]
) -> type[BaseModel]:
    """ 预言家查验阶段输出格式"""

    class SeerModel(BaseModel):
        target: Literal[
            tuple(agent.name for agent in agents)
        ] = Field(
            description="要查验的玩家姓名"
        )

        check_reason: str = Field(
            description="查验原因"
        )

    return SeerModel


class WitchActionModel(BaseModel):
    """女巫行动决策阶段输出格式"""

    use_antidote: bool = Field(
        description="是否使用解药",
        default=False
    )

    use_poison: bool = Field(
        description="是否使用毒药",
        default=False
    )

    target_name: str = Field(
        description="毒药使用目标",
        default=None
    )


def get_hunter_model(agents: list[AgentBase]) -> type[BaseModel]:
    """ 猎人行动阶段输出格式 """

    class HunterModel(BaseModel):
        shoot: bool = Field(
            description="是否发动猎人技能"
        )

        target: Optional[
            Literal[tuple(agent.name for agent in agents)]
        ] = Field(default=None)

    return HunterModel
