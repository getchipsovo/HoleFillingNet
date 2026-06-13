"""
方案二：注意力迁移知识蒸馏（Attention Transfer KD, AT）
==================================================================
教师：AlphaUNet(base=64) + HoleFillingUNet(base=64)  —— 冻结
学生：AlphaUNet(base=16) + HoleFillingUNet(base=16)  —— 保持双网络拓扑、通道瘦身

核心思想：通道数不同的教师/学生无法直接对齐特征张量，但二者在各层产生的
"空间注意力图"（沿通道聚合后的能量分布）维度仅与空间分辨率相关，可逐层对齐。
让学生在多个层级模仿教师"关注哪里"（边缘、孔洞、轮廓），从而迁移教师的归纳偏置。

总损失：
    L = L_task + λ_resp * L_resp + λ_at * L_AT
详细公式见同目录 README.md。
"""
import os
import sys

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import torch
import torch.nn.functional as F

from model import split_output
from train import compute_loss
from distill_common import unet_forward_features, load_teachers, count_params, spatial_attention
from distill_attention_transfer.student import build_alpha_student, build_main_student


# -------------------- 蒸馏超参 --------------------
LAMBDA_RESP = 1.0
LAMBDA_AT = 1000.0     # AT 损失数值较小，需较大权重（Zagoruyko & Komodakis, 2017）
AT_LEVELS = ['enc2', 'enc3', 'enc4', 'neck', 'dec4', 'dec3', 'dec2']
TEMP = 2.0


def attention_transfer_loss(feats_s, feats_t, levels=AT_LEVELS):
    """
    注意力迁移损失：
        L_AT = sum_j || A(F_S^j)/||A(F_S^j)|| - A(F_T^j)/||A(F_T^j)|| ||_2^2
    A(F) = mean_c |F_c|^2 为空间注意力图，逐样本 L2 归一化。
    """
    loss = 0.0
    for lv in levels:
        a_s = spatial_attention(feats_s[lv])
        a_t = spatial_attention(feats_t[lv])
        if a_s.shape != a_t.shape:
            # 同拓扑下空间分辨率一致，理论上不触发；保险起见做插值对齐
            n = min(a_s.shape[1], a_t.shape[1])
            a_s, a_t = a_s[:, :n], a_t[:, :n]
        loss = loss + F.mse_loss(a_s, a_t)
    return loss


def response_loss_alpha(z_s, z_t):
    ts = torch.sigmoid(z_t / TEMP)
    ss = torch.sigmoid(z_s / TEMP)
    return F.binary_cross_entropy(ss, ts) * (TEMP * TEMP)


def response_loss_main(pred_s, pred_t):
    s = split_output(pred_s)
    t = split_output(pred_t)
    return (
        F.l1_loss(s['depth'], t['depth'])
        + (1.0 - (s['normal'] * t['normal']).sum(1)).mean()
        + F.l1_loss(s['uv'], t['uv'])
        + F.l1_loss(s['matid'], t['matid'])
    )


def distill_step(alpha_s, main_s, alpha_t, main_t, inp, gt, gt_final,
                 view_dir, alpha_only=False):
    with torch.no_grad():
        fa_t = unet_forward_features(alpha_t, inp)
        fm_t = unet_forward_features(main_t, inp)

    fa_s = unet_forward_features(alpha_s, inp)
    fm_s = unet_forward_features(main_s, inp)

    student_alpha_logits = fa_s['out']
    student_main_pred = fm_s['out']

    # 任务损失
    l_task, m = compute_loss(student_main_pred, student_alpha_logits, gt, gt_final,
                             view_dir, alpha_only=alpha_only)

    # 响应蒸馏（两个网络分别对齐各自教师）
    l_resp = response_loss_alpha(student_alpha_logits, fa_t['out'])
    if not alpha_only:
        l_resp = l_resp + response_loss_main(student_main_pred, fm_t['out'])

    # 注意力迁移（两个网络分别迁移）
    l_at = attention_transfer_loss(fa_s, fa_t)
    if not alpha_only:
        l_at = l_at + attention_transfer_loss(fm_s, fm_t)

    total = l_task + LAMBDA_RESP * l_resp + LAMBDA_AT * l_at
    m = dict(m)
    m['resp'] = l_resp.item()
    m['at'] = l_at.item()
    m['task'] = l_task.item()
    return total, m


def train():
    from torch.utils.data import DataLoader
    from dataset import HoleFillingDataset

    DATASET_ROOT = r'C:/Project_source/datasetSun'
    GT_FINAL_ROOT = r'C:/Project_source/outputSun/Predicted_final/GT'
    ALPHA_CKPT = r'C:/Project_source/outputSun/checkpoints_unet_renderloss_alphaonly/best_alpha.pth'
    MAIN_CKPT = r'C:/Project_source/outputSun/checkpoints_unet_renderloss_alphaonly/best.pth'
    SAVE_DIR = r'C:/Project_source/outputSun/checkpoints_distill_attention_transfer'
    os.makedirs(SAVE_DIR, exist_ok=True)

    cam_params = dict(view_dir=[0.0, 0.0, -1.0], near=0.01, far=100.0)
    PATCH, STRIDE, BATCH, EPOCHS, LR = 384, 128, 2, 80, 1e-4
    STUDENT_BASE = 16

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

    alpha_t, main_t = load_teachers(ALPHA_CKPT, MAIN_CKPT, DEVICE, base=64)
    alpha_s = build_alpha_student(STUDENT_BASE).to(DEVICE)
    main_s = build_main_student(STUDENT_BASE).to(DEVICE)

    print('Teacher params: {:,}'.format(count_params(alpha_t) + count_params(main_t)))
    print('Student params: {:,}'.format(count_params(alpha_s) + count_params(main_s)))

    opt = torch.optim.Adam(list(alpha_s.parameters()) + list(main_s.parameters()), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    for ep in range(1, EPOCHS + 1):
        alpha_s.train(); main_s.train()
        alpha_only = ep <= 20
        for bi, (inp, gt, gt_final) in enumerate(tr_dl):
            inp = inp.to(DEVICE); gt = gt.to(DEVICE); gt_final = gt_final.to(DEVICE)
            opt.zero_grad()
            total, m = distill_step(alpha_s, main_s, alpha_t, main_t,
                                    inp, gt, gt_final, cam_params['view_dir'],
                                    alpha_only=alpha_only)
            total.backward()
            opt.step()
            if bi % 200 == 0:
                print('ep {} {}/{} total={:.4f} task={:.4f} resp={:.4f} at={:.6f}'.format(
                    ep, bi, len(tr_dl), total.item(), m['task'], m['resp'], m['at']),
                    flush=True)
        sched.step()
        if ep % 5 == 0:
            torch.save(alpha_s.state_dict(), os.path.join(SAVE_DIR, 'alpha_ep{:03d}.pth'.format(ep)))
            torch.save(main_s.state_dict(), os.path.join(SAVE_DIR, 'main_ep{:03d}.pth'.format(ep)))


if __name__ == '__main__':
    train()
