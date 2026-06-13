"""
蒸馏方案公共工具模块（三个蒸馏方案共享）。

包含：
1. unet_forward_features —— 在不修改原始 model.py 的前提下，复现 UNetBase.forward
   的中间过程，返回各层（编码器/瓶颈/解码器）特征，供特征级蒸馏使用。
2. load_teachers —— 加载冻结的教师双网络（AlphaUNet + HoleFillingUNet）。
3. count_params —— 统计参数量，便于对比压缩比。
"""
import os
import sys
import torch
import torch.nn as nn

# 允许从父目录导入 model.py / dataset.py / train.py
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from model import AlphaUNet, HoleFillingUNet  # noqa: E402


@torch.no_grad()
def _no_grad_guard():
    pass


def unet_forward_features(model, x):
    """
    复现 UNetBase.forward，逐层取出中间特征。

    返回 dict:
        enc1, enc2, enc3, enc4 : 编码器各级特征
        neck                   : 瓶颈特征
        dec4, dec3, dec2, dec1 : 解码器各级特征
        out                    : head 输出（logits）
    适用于任意以 UNetBase 为骨干的教师 / 学生网络。
    """
    e1 = model.enc1(x)
    e2 = model.enc2(e1)
    e3 = model.enc3(e2)
    e4 = model.enc4(e3)
    n = model.neck(e4)
    d4 = model.dec4(n, e4)
    d3 = model.dec3(d4, e3)
    d2 = model.dec2(d3, e2)
    d1 = model.dec1(d2, e1)
    out = model.head(d1)
    return {
        'enc1': e1, 'enc2': e2, 'enc3': e3, 'enc4': e4,
        'neck': n,
        'dec4': d4, 'dec3': d3, 'dec2': d2, 'dec1': d1,
        'out': out,
    }


def load_teachers(alpha_ckpt, main_ckpt, device, base=64):
    """加载并冻结教师双网络。"""
    alpha_t = AlphaUNet(base=base).to(device)
    main_t = HoleFillingUNet(base=base).to(device)
    if alpha_ckpt and os.path.exists(alpha_ckpt):
        alpha_t.load_state_dict(torch.load(alpha_ckpt, map_location=device))
        print('[teacher] AlphaUNet loaded from', alpha_ckpt)
    else:
        print('[teacher] WARNING: alpha ckpt not found, using random init:', alpha_ckpt)
    if main_ckpt and os.path.exists(main_ckpt):
        main_t.load_state_dict(torch.load(main_ckpt, map_location=device))
        print('[teacher] HoleFillingUNet loaded from', main_ckpt)
    else:
        print('[teacher] WARNING: main ckpt not found, using random init:', main_ckpt)

    for p in alpha_t.parameters():
        p.requires_grad_(False)
    for p in main_t.parameters():
        p.requires_grad_(False)
    alpha_t.eval()
    main_t.eval()
    return alpha_t, main_t


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def spatial_attention(feat, p=2, eps=1e-6):
    """
    空间注意力图：A(F) = sum_c |F_c|^p ，并做逐样本 L2 归一化展平。
    用于注意力迁移蒸馏（方案二）。返回 [B, H*W]。
    """
    am = feat.pow(p).mean(dim=1)               # [B, H, W]
    am = am.flatten(1)                          # [B, H*W]
    am = am / (am.norm(dim=1, keepdim=True) + eps)
    return am
