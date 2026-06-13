"""
方案三 学生网络：单流轻量 U-Net（base=32），输出 8 通道。

与方案一相同的"双网合一"思路，但配合多尺度特征模仿（FitNets）与两阶段渐进式蒸馏，
通过在多个解码/编码层级注入教师的中间监督，缓解小网络深层难优化的问题。
"""
import os
import sys

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from model import UNetBase  # noqa: E402


class TinyStudentUNet(UNetBase):
    IN_CH = 41
    OUT_CH = 8

    def __init__(self, base=32):
        super().__init__(in_ch=41, out_ch=8, base=base)


def split_student(out):
    return out[:, 0:1], out[:, 1:8]
