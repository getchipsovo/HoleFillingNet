"""
方案二 学生网络：保持"双网络拓扑"，但对每个网络做通道瘦身。

教师：AlphaUNet(base=64) + HoleFillingUNet(base=64)
学生：AlphaUNet(base=16) + HoleFillingUNet(base=16)
拓扑与教师完全一致（便于逐层注意力对齐），仅通道基数从 64 降到 16。
"""
import os
import sys

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from model import AlphaUNet, HoleFillingUNet  # noqa: E402


def build_alpha_student(base=16):
    return AlphaUNet(base=base)


def build_main_student(base=16):
    return HoleFillingUNet(base=base)
