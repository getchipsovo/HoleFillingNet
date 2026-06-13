"""
方案三：多尺度特征模仿 + 两阶段渐进式蒸馏（Multi-scale FitNets KD）
==================================================================
教师：AlphaUNet(base=64) + HoleFillingUNet(base=64)  —— 冻结
学生：TinyStudentUNet(base=32)，单网络、单次前向、输出 8 通道

核心思想（FitNets, Romero et al. 2015 的多尺度扩展）：小网络深层难以直接优化，
先用教师中间层"提示特征"（hint）在多个尺度上引导学生中间层（guided layer）逼近，
再做输出级蒸馏与任务训练。配合"先提示、后输出"的两阶段渐进式训练。

两阶段：
  阶段一（Hint）   : 仅最小化多尺度特征模仿损失 L_hint，初始化学生中间表征；
  阶段二（KD+Task）: 任务损失 + 输出蒸馏 + 较小权重的多尺度特征模仿。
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

from model import split_output
from train import compute_loss
from distill_common import unet_forward_features, load_teachers, count_params
from distill_multiscale_fitnet.student import TinyStudentUNet, split_student


# -------------------- 蒸馏超参 --------------------
HINT_LEVELS = ['enc4', 'neck', 'dec3', 'dec1']
HINT_WEIGHTS = {'enc4': 1.0, 'neck': 1.0, 'dec3': 1.0, 'dec1': 1.0}
LAMBDA_RESP = 1.0
LAMBDA_HINT_STAGE2 = 0.1     # 阶段二中提示损失的较小权重
TEMP = 2.0


class MultiScaleRegressor(nn.Module):
    """
    为每个提示层级配一个 1x1 卷积回归器 r_j，把学生中间特征通道映射到
    教师拼接特征通道，实现"异维特征"的多尺度对齐。
    """
    def __init__(self, student_base=32, teacher_base=64, levels=HINT_LEVELS):
        super().__init__()
        # UNetBase 各层通道倍率
        mult = {'enc1': 1, 'enc2': 2, 'enc3': 4, 'enc4': 8, 'neck': 16,
                'dec4': 8, 'dec3': 4, 'dec2': 2, 'dec1': 1}
        self.levels = levels
        self.reg = nn.ModuleDict()
        for lv in levels:
            s_ch = student_base * mult[lv]
            t_ch = 2 * teacher_base * mult[lv]   # 两个教师拼接
            self.reg[lv] = nn.Conv2d(s_ch, t_ch, kernel_size=1, bias=False)

    def forward(self, level, feat):
        return self.reg[level](feat)


def hint_loss(feats_s, feat_a_t, feat_m_t, regressor, weights=HINT_WEIGHTS):
    """
    多尺度特征模仿损失：
        L_hint = sum_j w_j * (1/N_j) * || F_T^j - r_j(F_S^j) ||_2^2
    其中 F_T^j 为两个教师在第 j 层特征的通道拼接。
    """
    total = 0.0
    for lv in regressor.levels:
        f_t = torch.cat([feat_a_t[lv], feat_m_t[lv]], dim=1)
        f_s = regressor(lv, feats_s[lv])
        if f_s.shape[2:] != f_t.shape[2:]:
            f_s = F.interpolate(f_s, size=f_t.shape[2:], mode='bilinear', align_corners=False)
        total = total + weights.get(lv, 1.0) * F.mse_loss(f_s, f_t)
    return total


def response_loss(z_s, pred_s, z_t, pred_t, alpha_only=False):
    ts = torch.sigmoid(z_t / TEMP)
    ss = torch.sigmoid(z_s / TEMP)
    l = F.binary_cross_entropy(ss, ts) * (TEMP * TEMP)
    if not alpha_only:
        s = split_output(pred_s); t = split_output(pred_t)
        l = l + (F.l1_loss(s['depth'], t['depth'])
                 + (1.0 - (s['normal'] * t['normal']).sum(1)).mean()
                 + F.l1_loss(s['uv'], t['uv'])
                 + F.l1_loss(s['matid'], t['matid']))
    return l


def train():
    from torch.utils.data import DataLoader
    from dataset import HoleFillingDataset

    DATASET_ROOT = r'C:/Project_source/datasetSun'
    GT_FINAL_ROOT = r'C:/Project_source/outputSun/Predicted_final/GT'
    ALPHA_CKPT = r'C:/Project_source/outputSun/checkpoints_unet_renderloss_alphaonly/best_alpha.pth'
    MAIN_CKPT = r'C:/Project_source/outputSun/checkpoints_unet_renderloss_alphaonly/best.pth'
    SAVE_DIR = r'C:/Project_source/outputSun/checkpoints_distill_multiscale_fitnet'
    os.makedirs(SAVE_DIR, exist_ok=True)

    cam_params = dict(view_dir=[0.0, 0.0, -1.0], near=0.01, far=100.0)
    PATCH, STRIDE, BATCH, LR = 384, 128, 2, 1e-4
    HINT_EPOCHS = 15        # 阶段一
    KD_EPOCHS = 65          # 阶段二
    STUDENT_BASE = 32
    TEACHER_BASE = 64

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', DEVICE)

    ds = HoleFillingDataset(DATASET_ROOT, cam_params, patch_size=PATCH, stride=STRIDE,
                            gt_final_root=GT_FINAL_ROOT)
    ids = ds.frame_ids
    n_val = max(1, int(len(ids) * 0.1))
    tr_ids = ids[:-n_val]
    tr_ds = HoleFillingDataset(DATASET_ROOT, cam_params, patch_size=PATCH, stride=STRIDE,
                               frame_ids=tr_ids, cache_size=min(30, len(tr_ids)),
                               gt_final_root=GT_FINAL_ROOT)
    tr_dl = DataLoader(tr_ds, batch_size=BATCH, shuffle=True, num_workers=0)

    alpha_t, main_t = load_teachers(ALPHA_CKPT, MAIN_CKPT, DEVICE, base=TEACHER_BASE)
    student = TinyStudentUNet(STUDENT_BASE).to(DEVICE)
    regressor = MultiScaleRegressor(STUDENT_BASE, TEACHER_BASE).to(DEVICE)

    print('Teacher params: {:,}'.format(count_params(alpha_t) + count_params(main_t)))
    print('Student params: {:,}'.format(count_params(student)))

    # ---------------- 阶段一：Hint 训练 ----------------
    opt1 = torch.optim.Adam(list(student.parameters()) + list(regressor.parameters()), lr=LR)
    print('==== Stage 1: hint (feature mimicking) ====')
    for ep in range(1, HINT_EPOCHS + 1):
        student.train()
        for bi, (inp, gt, gt_final) in enumerate(tr_dl):
            inp = inp.to(DEVICE)
            with torch.no_grad():
                fa_t = unet_forward_features(alpha_t, inp)
                fm_t = unet_forward_features(main_t, inp)
            fs = unet_forward_features(student, inp)
            l = hint_loss(fs, fa_t, fm_t, regressor)
            opt1.zero_grad(); l.backward(); opt1.step()
            if bi % 200 == 0:
                print('[hint] ep {} {}/{} L_hint={:.4f}'.format(ep, bi, len(tr_dl), l.item()), flush=True)

    # ---------------- 阶段二：KD + Task ----------------
    opt2 = torch.optim.Adam(list(student.parameters()) + list(regressor.parameters()), lr=LR)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=KD_EPOCHS)
    print('==== Stage 2: output KD + task ====')
    for ep in range(1, KD_EPOCHS + 1):
        student.train()
        alpha_only = ep <= 10
        for bi, (inp, gt, gt_final) in enumerate(tr_dl):
            inp = inp.to(DEVICE); gt = gt.to(DEVICE); gt_final = gt_final.to(DEVICE)
            with torch.no_grad():
                fa_t = unet_forward_features(alpha_t, inp)
                fm_t = unet_forward_features(main_t, inp)
            fs = unet_forward_features(student, inp)
            z_s, pred_s = split_student(fs['out'])

            l_task, m = compute_loss(pred_s, z_s, gt, gt_final,
                                     cam_params['view_dir'], alpha_only=alpha_only)
            l_resp = response_loss(z_s, pred_s, fa_t['out'], fm_t['out'], alpha_only=alpha_only)
            l_hint = hint_loss(fs, fa_t, fm_t, regressor)
            total = l_task + LAMBDA_RESP * l_resp + LAMBDA_HINT_STAGE2 * l_hint
            opt2.zero_grad(); total.backward(); opt2.step()
            if bi % 200 == 0:
                print('[kd] ep {} {}/{} total={:.4f} task={:.4f} resp={:.4f} hint={:.4f}'.format(
                    ep, bi, len(tr_dl), total.item(), l_task.item(), l_resp.item(), l_hint.item()),
                    flush=True)
        sched2.step()
        if ep % 5 == 0:
            torch.save(student.state_dict(), os.path.join(SAVE_DIR, 'student_ep{:03d}.pth'.format(ep)))


if __name__ == '__main__':
    train()
