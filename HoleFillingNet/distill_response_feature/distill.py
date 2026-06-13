"""
方案一：响应蒸馏 + 隐层特征对齐蒸馏（Response-based + Feature-based KD）
==================================================================
教师：AlphaUNet(base=64) + HoleFillingUNet(base=64)  —— 冻结
学生：MergedStudentUNet(base=24)                      —— 单网络、单次前向

总损失：
    L = L_task + λ_resp * L_resp + λ_feat * L_feat
其中：
  - L_task : 原训练管线的 SDF 边缘加权多目标损失（监督真值）
  - L_resp : 响应蒸馏，学生输出对齐教师输出
  - L_feat : 隐层特征对齐蒸馏，学生解码器末层特征经可学习线性变换 W 对齐教师拼接特征

详细公式见同目录 README.md。
"""
import os
import sys

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import split_alpha, split_output
from train import compute_loss
from distill_common import unet_forward_features, load_teachers, count_params
from distill_response_feature.student import MergedStudentUNet, split_student


# -------------------- 蒸馏超参 --------------------
LAMBDA_RESP = 1.0      # 响应蒸馏权重
LAMBDA_FEAT = 0.5      # 特征对齐蒸馏权重
TEMP = 2.0             # alpha 软标签温度


class FeatureProjector(nn.Module):
    """可学习线性变换 W：把学生末层特征通道映射到教师拼接特征通道。"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x):
        return self.proj(x)


def response_distill_loss(student_alpha_logits, student_main_pred,
                          teacher_alpha_logits, teacher_main_pred):
    """
    响应蒸馏：让学生输出贴近教师输出。
      - alpha：带温度的软标签 KL 散度（概率分布对齐）
      - 几何/材质：在各通道激活后做 L1
    """
    # alpha 软标签蒸馏
    ts = torch.sigmoid(teacher_alpha_logits / TEMP)
    ss = torch.sigmoid(student_alpha_logits / TEMP)
    l_alpha = F.binary_cross_entropy(ss, ts) * (TEMP * TEMP)

    # 几何/材质响应蒸馏（激活后空间一致）
    t = split_output(teacher_main_pred)
    s = split_output(student_main_pred)
    l_main = (
        F.l1_loss(s['depth'], t['depth'])
        + (1.0 - (s['normal'] * t['normal']).sum(1)).mean()
        + F.l1_loss(s['uv'], t['uv'])
        + F.l1_loss(s['matid'], t['matid'])
    )
    return l_alpha + l_main


def feature_distill_loss(student_feat, teacher_feat_cat, projector):
    """
    隐层特征对齐蒸馏：
        L_feat = (1/N) * || F_T - W * F_S ||_2^2
    其中 W 为可学习线性变换（1x1 卷积），N 为特征元素总数。
    """
    proj = projector(student_feat)
    if proj.shape[2:] != teacher_feat_cat.shape[2:]:
        proj = F.interpolate(proj, size=teacher_feat_cat.shape[2:],
                             mode='bilinear', align_corners=False)
    return F.mse_loss(proj, teacher_feat_cat)


def build_student(base=24):
    return MergedStudentUNet(base=base)


def distill_step(student, projector, alpha_t, main_t, inp, gt, gt_final,
                 view_dir, alpha_only=False):
    """单个 batch 的蒸馏前向，返回 (total_loss, metric_dict)。"""
    # ---- 教师前向（冻结，取末层特征 + 输出） ----
    with torch.no_grad():
        feat_a = unet_forward_features(alpha_t, inp)
        feat_m = unet_forward_features(main_t, inp)
        teacher_alpha_logits = feat_a['out']
        teacher_main_pred = feat_m['out']
        teacher_feat_cat = torch.cat([feat_a['dec1'], feat_m['dec1']], dim=1)

    # ---- 学生前向 ----
    feat_s = unet_forward_features(student, inp)
    student_out = feat_s['out']
    student_alpha_logits, student_main_pred = split_student(student_out)

    # ---- 任务损失（监督真值，复用原管线） ----
    l_task, m = compute_loss(student_main_pred, student_alpha_logits, gt, gt_final,
                             view_dir, alpha_only=alpha_only)

    # ---- 响应蒸馏 ----
    l_resp = response_distill_loss(student_alpha_logits, student_main_pred,
                                   teacher_alpha_logits, teacher_main_pred)

    # ---- 特征对齐蒸馏 ----
    l_feat = feature_distill_loss(feat_s['dec1'], teacher_feat_cat, projector)

    total = l_task + LAMBDA_RESP * l_resp + LAMBDA_FEAT * l_feat
    m = dict(m)
    m['resp'] = l_resp.item()
    m['feat'] = l_feat.item()
    m['task'] = l_task.item()
    return total, m


def train():
    from torch.utils.data import DataLoader
    from dataset import HoleFillingDataset

    DATASET_ROOT = r'C:/Project_source/datasetSun'
    GT_FINAL_ROOT = r'C:/Project_source/outputSun/Predicted_final/GT'
    ALPHA_CKPT = r'C:/Project_source/outputSun/checkpoints_unet_renderloss_alphaonly/best_alpha.pth'
    MAIN_CKPT = r'C:/Project_source/outputSun/checkpoints_unet_renderloss_alphaonly/best.pth'
    SAVE_DIR = r'C:/Project_source/outputSun/checkpoints_distill_response_feature'
    os.makedirs(SAVE_DIR, exist_ok=True)

    cam_params = dict(view_dir=[0.0, 0.0, -1.0], near=0.01, far=100.0)
    PATCH, STRIDE, BATCH, EPOCHS, LR = 384, 128, 2, 80, 1e-4
    STUDENT_BASE = 24

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', DEVICE)

    ds = HoleFillingDataset(DATASET_ROOT, cam_params, patch_size=PATCH, stride=STRIDE,
                            gt_final_root=GT_FINAL_ROOT)
    ids = ds.frame_ids
    n_val = max(1, int(len(ids) * 0.1))
    tr_ids, va_ids = ids[:-n_val], ids[-n_val:]
    tr_ds = HoleFillingDataset(DATASET_ROOT, cam_params, patch_size=PATCH, stride=STRIDE,
                               frame_ids=tr_ids, cache_size=min(30, len(tr_ids)),
                               gt_final_root=GT_FINAL_ROOT)
    tr_dl = DataLoader(tr_ds, batch_size=BATCH, shuffle=True, num_workers=0)

    alpha_t, main_t = load_teachers(ALPHA_CKPT, MAIN_CKPT, DEVICE, base=64)

    student = build_student(STUDENT_BASE).to(DEVICE)
    # 教师拼接特征通道 = 64 + 64 = 128；学生末层通道 = STUDENT_BASE
    projector = FeatureProjector(STUDENT_BASE, 64 + 64).to(DEVICE)

    print('Teacher params (two nets): {:,}'.format(
        count_params(alpha_t) + count_params(main_t)))
    print('Student params (single net): {:,}'.format(count_params(student)))

    opt = torch.optim.Adam(list(student.parameters()) + list(projector.parameters()), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    for ep in range(1, EPOCHS + 1):
        student.train()
        alpha_only = ep <= 20
        for bi, (inp, gt, gt_final) in enumerate(tr_dl):
            inp = inp.to(DEVICE); gt = gt.to(DEVICE); gt_final = gt_final.to(DEVICE)
            opt.zero_grad()
            total, m = distill_step(student, projector, alpha_t, main_t,
                                    inp, gt, gt_final, cam_params['view_dir'],
                                    alpha_only=alpha_only)
            total.backward()
            opt.step()
            if bi % 200 == 0:
                print('ep {} {}/{} total={:.4f} task={:.4f} resp={:.4f} feat={:.4f}'.format(
                    ep, bi, len(tr_dl), total.item(), m['task'], m['resp'], m['feat']),
                    flush=True)
        sched.step()
        if ep % 5 == 0:
            torch.save(student.state_dict(),
                       os.path.join(SAVE_DIR, 'student_ep{:03d}.pth'.format(ep)))


if __name__ == '__main__':
    train()
