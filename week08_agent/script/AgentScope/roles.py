"""
游戏角色与阵营配置
"""
class GameRoles:
    # 游戏角色定义
    ROLES = {
        "狼人": {
            "ability": "每晚可以与队友协商击杀一名玩家",
            "team": "狼人阵营"
        },
        "预言家": {
            "ability": "每晚可以查验一名玩家的身份",
            "team": "好人阵营"
        },
        "女巫": {
            "ability": "拥有解药和毒药各一瓶",
            "team": "好人阵营"
        },
        "村民": {
            "ability": "通过推理和投票找出狼人",
            "team": "好人阵营"
        },
        "猎人": {
            "ability": "被淘汰时可以带走一名玩家",
            "team": "好人阵营"
        }
    }

    # 三国人物的性格特点
    CHARACTER_TRAITS = {
        "刘备": "仁德宽厚，善于团结众人",
        "关羽": "忠义刚烈，言辞直接",
        "张飞": "性格豪爽，容易冲动",
        "诸葛亮": "智慧超群，善于分析",
        "赵云": "忠勇双全，话语简洁",
        "曹操": "雄才大略，善于权谋",
        "司马懿": "深谋远虑，城府极深",
        "周瑜": "才华横溢，略显傲气",
        "孙权": "善于决断，话语果决"
    }

    # 表明这是一个类方法，可以直接通过类名调用，无需先实例化对象
    @classmethod
    def get_role_ability(cls, role: str) -> str:
        return cls.ROLES[role]["ability"]

    @classmethod
    def get_character_trait(cls, character: str) -> str:
        return cls.CHARACTER_TRAITS[character]

    @classmethod
    def get_standard_setup(cls, player_count: int) -> list[str]:
        if player_count == 6:
            return[
                 "狼人", "狼人", "预言家",
                "女巫", "村民", "村民"
            ]

        elif player_count == 8:
            return [
                "狼人", "狼人", "狼人",
                "预言家", "女巫", "猎人",
                "村民", "村民"
            ]
        raise ValueError("暂时仅支持6人或8人游戏")