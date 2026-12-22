"""SkillSpec → StrikeScorer 输入。"""
from strike_parts import GROUP_NAMES

def seat_group_matrix_from_skill(skill):
    return [[g in skill.strike_groups for g in GROUP_NAMES]]
