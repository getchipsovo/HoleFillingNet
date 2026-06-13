"""
方案一 学生网络：双网络合并为单一轻量 U-Net。

教师为两个 base=64 的 U-Net（AlphaUNet + HoleFillingUNet），需两次前向。
学生用一个 base=24 的 U-Net 同时输出 8 通道：
    ch0      : alpha logits
    ch1..7   : depth / normal(xyz) / uv(uv) / matid
从而把"两次前向"压缩为"一次前向"，参数量大幅下降。
"""
import os
import sys

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from model import UNetBase  # noqa: E402


class MergedStudentUNet(UNetBase):
    """单流学生：输入 41 通道，输出 8 通道（alpha + 7 路几何/材质）。"""
    IN_CH = 41
    OUT_CH = 8

    def __init__(self, base=24):
        super().__init__(in_ch=41, out_ch=8, base=base)


def split_student(out):
    """把学生 8 通道输出拆成 alpha_logits[B,1] 与 main_pred[B,7]。"""
    alpha_logits = out[:, 0:1]
    main_pred = out[:, 1:8]
    return alpha_logits, main_pred
