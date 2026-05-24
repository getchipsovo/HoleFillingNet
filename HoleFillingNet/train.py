import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy.ndimage import distance_transform_edt
from dataset import HoleFillingDataset
from model import HoleFillingUNet, split_output


# def _sobel_gradient_magnitude(x):
#     """Per-channel Sobel magnitude, [B,C,H,W] -> [B,C,H,W]."""
#     b, c, _, _ = x.shape
#     device, dtype = x.device, x.dtype
#     kx = torch.tensor(
#         [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
#         device=device, dtype=dtype,
#     ).view(1, 1, 3, 3).expand(c, 1, 3, 3).contiguous()
#     ky = torch.tensor(
#         [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
#         device=device, dtype=dtype,
#     ).view(1, 1, 3, 3).expand(c, 1, 3, 3).contiguous()
#     gx = F.conv2d(x, kx, padding=1, groups=c)
#     gy = F.conv2d(x, ky, padding=1, groups=c)
#     return torch.sqrt(gx * gx + gy * gy + 1e-12)


LAMBDA_DEPTH = 1.0
LAMBDA_NORMAL = 1.0
LAMBDA_UV = 0.5
LAMBDA_MATID = 0.5
LAMBDA_ALPHA = 2.0
LAMBDA_RENDER = 0.5
RENDER_PROXY_WEIGHT = 0.35
RENDER_FINAL_WEIGHT = 0.65
ALPHA_ONLY_EPOCHS = 20

# Edge-aware loss weight parameters
EDGE_SCALE = 10.0       # 边界处的最大权重
EDGE_DECAY_EXP = 2.0   # 衰减指数（非线性控制，越大边界处越突出）


def compute_sdf_weight(gt_alpha):
    """
    计算基于 SDF 的权重图（PyTorch 版本）。

    1. 检测边界（Sobel）
    2. 计算 SDF（到边界的距离）
    3. 全图归一化：[0, max_dist] → [0, 1]
    4. 非线性反幂映射：weight = EDGE_SCALE × (1 - normalized_dist)^decay_exp

    Args:
        gt_alpha: GT alpha tensor [B, 1, H, W]

    Returns:
        weight: [B, 1, H, W] 权重图，边界处权重高，向内/向外递减
    """
    device, dtype = gt_alpha.device, gt_alpha.dtype

    # 1. Sobel 边缘检测
    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        device=device, dtype=dtype,
    ).view(1, 1, 3, 3)

    sobel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        device=device, dtype=dtype,
    ).view(1, 1, 3, 3)

    grad_x = F.conv2d(gt_alpha, sobel_x, padding=1)
    grad_y = F.conv2d(gt_alpha, sobel_y, padding=1)
    grad_magnitude = torch.sqrt(grad_x * grad_x + grad_y * grad_y + 1e-8)

    # 2. 边界 mask
    boundary = (grad_magnitude > 0.1).float()

    # 3. 距离变换（转回 CPU 用 scipy）
    boundary_np = boundary.squeeze(1).cpu().numpy()
    dist_np = distance_transform_edt(1 - boundary_np)

    # 4. 归一化 + 非线性反幂映射
    max_dist = max(dist_np.max(), 1e-8)
    normalized_dist = dist_np / max_dist
    weight_np = EDGE_SCALE * np.power(1.0 - normalized_dist, EDGE_DECAY_EXP)

    # 5. 转回 PyTorch
    weight = torch.from_numpy(weight_np).to(device).unsqueeze(1)

    return weight


def tonemap_tensor(x):
    x = torch.clamp(x, min=0.0)
    x = x / (1.0 + x)
    x = torch.clamp(x, 1e-6, 1.0)
    return x.pow(1.0 / 2.2)


def get_material_properties(matid):
    base = torch.cat([
        0.35 + 0.45 * matid,
        0.25 + 0.55 * (1.0 - torch.abs(matid - 0.5) * 2.0),
        0.30 + 0.40 * (1.0 - matid),
    ], dim=1)
    roughness = torch.clamp(0.18 + 0.72 * (1.0 - matid), 0.08, 0.95)
    metallic = torch.clamp(0.05 + 0.90 * matid, 0.0, 1.0)
    return base, roughness, metallic


def apply_alpha_mask(parts, alpha_mask):
    return {
        'depth': parts['depth'] * alpha_mask,
        'normal': parts['normal'] * alpha_mask,
        'uv': parts['uv'] * alpha_mask,
        'matid': parts['matid'] * alpha_mask,
        'alpha_logits': parts['alpha_logits'],
        'alpha_prob': parts['alpha_prob'],
        'alpha_hard': alpha_mask,
        'alpha': alpha_mask,
    }


def render_from_gbuffer(parts, view_dir):
    alpha = parts['alpha'].clamp(0.0, 1.0)
    mask = (alpha > 0.5).float()

    normal = F.normalize(parts['normal'], dim=1, eps=1e-4)
    depth = parts['depth'].clamp(0.0, 1.0)
    uv = parts['uv'].clamp(0.0, 1.0)
    matid = parts['matid'].clamp(0.0, 1.0)

    b, _, h, w = depth.shape
    device = depth.device
    dtype = depth.dtype

    view = torch.tensor(view_dir, device=device, dtype=dtype).view(1, 3, 1, 1)
    view = F.normalize(view.expand(b, -1, h, w), dim=1)

    light_dir = torch.tensor([0.35, 0.55, 0.76], device=device, dtype=dtype).view(1, 3, 1, 1)
    light_dir = F.normalize(light_dir.expand(b, -1, h, w), dim=1)
    fill_dir = torch.tensor([-0.60, 0.25, 0.76], device=device, dtype=dtype).view(1, 3, 1, 1)
    fill_dir = F.normalize(fill_dir.expand(b, -1, h, w), dim=1)
    half_vec = F.normalize(light_dir + view, dim=1)

    ndotl = torch.clamp((normal * light_dir).sum(dim=1, keepdim=True), 0.0, 1.0)
    ndotv = torch.clamp((normal * view).sum(dim=1, keepdim=True), 0.0, 1.0)
    ndotfill = torch.clamp((normal * fill_dir).sum(dim=1, keepdim=True), 0.0, 1.0)
    ndoth = torch.clamp((normal * half_vec).sum(dim=1, keepdim=True), 0.0, 1.0)

    base_color, roughness, metallic = get_material_properties(matid)

    uv_tint = torch.cat([
        0.55 + 0.45 * uv[:, 0:1],
        0.45 + 0.55 * uv[:, 1:2],
        0.60 + 0.40 * (1.0 - 0.5 * (uv[:, 0:1] + uv[:, 1:2])),
    ], dim=1)
    base_color = torch.clamp(base_color * uv_tint, 0.0, 1.5)

    depth_fog = torch.exp(-3.0 * depth)
    ambient = base_color * (0.10 + 0.22 * depth_fog)
    diffuse = base_color * (0.70 * ndotl + 0.18 * ndotfill)

    shininess = 8.0 + (1.0 - roughness) * 56.0
    specular_strength = 0.04 + 0.55 * metallic
    specular = specular_strength * torch.pow(ndoth, shininess)
    fresnel = 0.04 + 0.96 * torch.pow(1.0 - ndotv, 5.0)
    specular_rgb = specular * fresnel.expand_as(base_color)

    rim = 0.12 * torch.pow(1.0 - ndotv, 2.0)
    emission = 0.06 * torch.cat([
        uv[:, 0:1] * matid,
        uv[:, 1:2] * (1.0 - matid),
        0.5 * (uv[:, 0:1] + uv[:, 1:2]),
    ], dim=1)

    color = ambient + diffuse + specular_rgb + rim + emission
    color = color * mask
    return tonemap_tensor(color)


def compute_loss(pred, gt, gt_final, view_dir, alpha_only=False):
    parts = split_output(pred)
    gt_alpha = gt[:, 7:8]
    eps = 1e-6
    zero = pred.new_tensor(0.0)

    sdf_weight = compute_sdf_weight(gt_alpha)

    l_alpha = (F.binary_cross_entropy_with_logits(parts['alpha_logits'], gt_alpha, reduction='none') * sdf_weight).sum() / (sdf_weight.sum() + eps)

    if alpha_only:
        total = LAMBDA_ALPHA * l_alpha
        return total, dict(
            depth=0.0,
            normal=0.0,
            uv=0.0,
            matid=0.0,
            alpha=l_alpha.item(),
            render=0.0,
            render_proxy=0.0,
            render_final=0.0,
            w_depth=0.0,
            w_normal=0.0,
            w_uv=0.0,
            w_matid=0.0,
            w_alpha=(LAMBDA_ALPHA * l_alpha).item(),
            w_render=0.0,
        )

    masked_parts = apply_alpha_mask(parts, parts['alpha_hard'])
    gt_depth = gt[:, 0:1]
    gt_normal = gt[:, 1:4]
    gt_uv = gt[:, 4:6]
    gt_matid = gt[:, 6:7]

    l_depth = (torch.abs(masked_parts['depth'] - gt_depth) * sdf_weight).sum() / (sdf_weight.sum() + eps)

    if LAMBDA_NORMAL != 0.0:
        pred_normal = F.normalize(masked_parts['normal'] + (1.0 - gt_alpha), dim=1, eps=1e-4)
        gt_normal_unit = F.normalize(gt_normal + (1.0 - gt_alpha), dim=1, eps=1e-4)
        cos = (pred_normal * gt_normal_unit).sum(dim=1, keepdim=True).clamp(-1, 1)
        l_normal = ((1.0 - cos) * sdf_weight).sum() / (sdf_weight.sum() + eps)
    else:
        l_normal = zero

    l_uv = (torch.abs(masked_parts['uv'] - gt_uv) * sdf_weight).sum() / (sdf_weight.sum() + eps)
    l_matid = (torch.abs(masked_parts['matid'] - gt_matid) * sdf_weight).sum() / (sdf_weight.sum() + eps)

    l_render_proxy = zero
    l_render_final = zero
    l_render = zero
    if LAMBDA_RENDER != 0.0:
        gt_parts = {
            'depth': gt_depth,
            'normal': F.normalize(gt_normal + (1.0 - gt_alpha), dim=1, eps=1e-4),
            'uv': gt_uv,
            'matid': gt_matid,
            'alpha': gt_alpha,
        }

        pred_render = render_from_gbuffer(masked_parts, view_dir)
        gt_render_proxy = render_from_gbuffer(gt_parts, view_dir)
        gt_render_target = tonemap_tensor(gt_final)

        l_render_proxy = (torch.abs(pred_render - gt_render_proxy) * sdf_weight).sum() / (sdf_weight.sum() + eps)
        l_render_final = (torch.abs(pred_render - gt_render_target) * sdf_weight).sum() / (sdf_weight.sum() + eps)
        l_render = RENDER_PROXY_WEIGHT * l_render_proxy + RENDER_FINAL_WEIGHT * l_render_final

    total = (
        LAMBDA_DEPTH * l_depth
        + LAMBDA_NORMAL * l_normal
        + LAMBDA_UV * l_uv
        + LAMBDA_MATID * l_matid
        + LAMBDA_ALPHA * l_alpha
        + LAMBDA_RENDER * l_render
    )
    return total, dict(
        depth=l_depth.item(),
        normal=l_normal.item(),
        uv=l_uv.item(),
        matid=l_matid.item(),
        alpha=l_alpha.item(),
        render=l_render.item(),
        render_proxy=l_render_proxy.item(),
        render_final=l_render_final.item(),
        w_depth=(LAMBDA_DEPTH * l_depth).item(),
        w_normal=(LAMBDA_NORMAL * l_normal).item(),
        w_uv=(LAMBDA_UV * l_uv).item(),
        w_matid=(LAMBDA_MATID * l_matid).item(),
        w_alpha=(LAMBDA_ALPHA * l_alpha).item(),
        w_render=(LAMBDA_RENDER * l_render).item(),
    )



def train():
    DATASET_ROOT = r'E:/ocr/datasetSun'
    GT_FINAL_ROOT = r'E:/ocr/outputSun/Predicted_final/GT'
    SAVE_DIR = r'E:/ocr/outputSun/checkpoints_unet_renderloss_alphaonly'
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 继续训练的设置
    RESUME_FROM_EPOCH = None  # 设置为 None 表示从头训练，设置为数字表示从该 epoch 继续
    EXTEND_EPOCHS = 200     # 继续训练的总轮数

    cam_params = dict(view_dir=[0.0, 0.0, -1.0], near=0.01, far=100.0)
    PATCH, STRIDE, BATCH, EPOCHS, LR = 384, 128, 2, EXTEND_EPOCHS, 5e-5
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', DEVICE)
    print('torch version:', torch.__version__)
    print('cuda available:', torch.cuda.is_available(), 'torch.version.cuda:', torch.version.cuda)
    print('Loss weights: depth={} normal={} uv={} matid={} alpha={} render={}'.format(
        LAMBDA_DEPTH, LAMBDA_NORMAL, LAMBDA_UV, LAMBDA_MATID, LAMBDA_ALPHA, LAMBDA_RENDER))
    print('Render mix: proxy={} final={}'.format(RENDER_PROXY_WEIGHT, RENDER_FINAL_WEIGHT))
    print('Alpha-only warmup epochs:', ALPHA_ONLY_EPOCHS)
    print('SDF loss weight: EDGE_SCALE={} DECAY_EXP={}'.format(EDGE_SCALE, EDGE_DECAY_EXP))

    full_ds = HoleFillingDataset(DATASET_ROOT, cam_params, patch_size=PATCH, stride=STRIDE,
                                 gt_final_root=GT_FINAL_ROOT)
    all_frame_ids = full_ds.frame_ids
    n_val_frames = max(1, int(len(all_frame_ids) * 0.1))
    val_frame_ids = all_frame_ids[-n_val_frames:]
    train_frame_ids = all_frame_ids[:-n_val_frames]

    tr_ds = HoleFillingDataset(DATASET_ROOT, cam_params, patch_size=PATCH, stride=STRIDE,
                               frame_ids=train_frame_ids, cache_size=8,
                               gt_final_root=GT_FINAL_ROOT)
    va_ds = HoleFillingDataset(DATASET_ROOT, cam_params, patch_size=PATCH, stride=STRIDE,
                               frame_ids=val_frame_ids, cache_size=4,
                               gt_final_root=GT_FINAL_ROOT)

    cpu_count = os.cpu_count() or 8
    num_workers = min(8, max(1, cpu_count - 1))
    tr_dl = DataLoader(tr_ds, batch_size=BATCH, shuffle=True,
                       num_workers=num_workers,
                       pin_memory=(DEVICE.type == 'cuda'),
                       persistent_workers=(num_workers > 0),
                       prefetch_factor=4 if num_workers > 0 else None)
    va_dl = DataLoader(va_ds, batch_size=BATCH, shuffle=False,
                       num_workers=num_workers,
                       pin_memory=(DEVICE.type == 'cuda'),
                       persistent_workers=(num_workers > 0),
                       prefetch_factor=4 if num_workers > 0 else None)

    print('Train frames:', len(train_frame_ids), ' Val frames:', len(val_frame_ids))
    print('Train patches:', len(tr_ds), ' Val patches:', len(va_ds))

    model = HoleFillingUNet().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    start_epoch = 1
    if RESUME_FROM_EPOCH is not None:
        ckpt_path = os.path.join(SAVE_DIR, 'epoch_{:03d}.pth'.format(RESUME_FROM_EPOCH))
        if os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
            for _ in range(RESUME_FROM_EPOCH):
                sched.step()
            start_epoch = RESUME_FROM_EPOCH + 1
            print('Resumed from epoch {}, lr={:.2e}'.format(RESUME_FROM_EPOCH, opt.param_groups[0]['lr']))
        else:
            print('WARNING: checkpoint {} not found, starting from scratch'.format(ckpt_path))

    def _acc_metrics(sum_dict, m):
        if sum_dict is None:
            sum_dict = {k: 0.0 for k in m}
        for k in m:
            sum_dict[k] += m[k]
        return sum_dict

    def _avg_metrics(sum_dict, n_batches):
        return {k: sum_dict[k] / n_batches for k in sum_dict}

    best_alpha = float('inf')
    best_full = float('inf')
    for ep in range(start_epoch, EPOCHS + 1):
        alpha_only = ep <= ALPHA_ONLY_EPOCHS
        stage_name = 'alpha_only' if alpha_only else 'full_gbuffer'

        model.train()
        tl = 0.0
        tr_sum = None
        for inp, gt, gt_final in tr_dl:
            inp = inp.to(DEVICE).contiguous()
            gt = gt.to(DEVICE).contiguous()
            gt_final = gt_final.to(DEVICE).contiguous()
            opt.zero_grad()
            pred = model(inp)
            loss, m = compute_loss(pred, gt, gt_final, cam_params['view_dir'], alpha_only=alpha_only)
            loss.backward()
            opt.step()
            tl += loss.item()
            tr_sum = _acc_metrics(tr_sum, m)
        tl /= len(tr_dl)
        tr_avg = _avg_metrics(tr_sum, len(tr_dl))

        model.eval()
        vl = 0.0
        va_sum = None
        with torch.no_grad():
            for inp, gt, gt_final in va_dl:
                inp = inp.to(DEVICE).contiguous()
                gt = gt.to(DEVICE).contiguous()
                gt_final = gt_final.to(DEVICE).contiguous()
                pred = model(inp)
                loss, m = compute_loss(pred, gt, gt_final, cam_params['view_dir'], alpha_only=alpha_only)
                vl += loss.item()
                va_sum = _acc_metrics(va_sum, m)
        vl /= len(va_dl)
        va_avg = _avg_metrics(va_sum, len(va_dl))
        sched.step()

        print('Epoch', ep, 'stage', stage_name, 'train_total', round(tl, 6), 'val_total', round(vl, 6))
        print('  [train] raw: depth={:.6f} normal={:.6f} uv={:.6f} matid={:.6f} alpha={:.6f} render={:.6f} (proxy={:.6f}, final={:.6f})'.format(
            tr_avg['depth'], tr_avg['normal'], tr_avg['uv'], tr_avg['matid'], tr_avg['alpha'],
            tr_avg['render'], tr_avg['render_proxy'], tr_avg['render_final']))
        print('  [train] weighted (sum=total): d={:.6f} n={:.6f} uv={:.6f} mid={:.6f} a={:.6f} r={:.6f} sum={:.6f}'.format(
            tr_avg['w_depth'], tr_avg['w_normal'], tr_avg['w_uv'], tr_avg['w_matid'],
            tr_avg['w_alpha'], tr_avg['w_render'],
            tr_avg['w_depth'] + tr_avg['w_normal'] + tr_avg['w_uv'] + tr_avg['w_matid']
            + tr_avg['w_alpha'] + tr_avg['w_render']))
        print('  [val]   raw: depth={:.6f} normal={:.6f} uv={:.6f} matid={:.6f} alpha={:.6f} render={:.6f} (proxy={:.6f}, final={:.6f})'.format(
            va_avg['depth'], va_avg['normal'], va_avg['uv'], va_avg['matid'], va_avg['alpha'],
            va_avg['render'], va_avg['render_proxy'], va_avg['render_final']))
        print('  [val]   weighted: d={:.6f} n={:.6f} uv={:.6f} mid={:.6f} a={:.6f} r={:.6f} sum={:.6f}'.format(
            va_avg['w_depth'], va_avg['w_normal'], va_avg['w_uv'], va_avg['w_matid'],
            va_avg['w_alpha'], va_avg['w_render'],
            va_avg['w_depth'] + va_avg['w_normal'] + va_avg['w_uv'] + va_avg['w_matid']
            + va_avg['w_alpha'] + va_avg['w_render']))

        if ep % 5 == 0:
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, 'epoch_{:03d}.pth'.format(ep)))

        if alpha_only:
            if vl < best_alpha:
                best_alpha = vl
                torch.save(model.state_dict(), os.path.join(SAVE_DIR, 'best_alpha.pth'))
                print('  -> best alpha saved val', round(best_alpha, 4))
        else:
            if vl < best_full:
                best_full = vl
                torch.save(model.state_dict(), os.path.join(SAVE_DIR, 'best.pth'))
                torch.save(model.state_dict(), os.path.join(SAVE_DIR, 'best_full.pth'))
                print('  -> best full saved val', round(best_full, 4))


if __name__ == '__main__':
    train()
