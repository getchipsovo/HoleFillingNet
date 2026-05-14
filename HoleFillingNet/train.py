import os
import sys
import time
import multiprocessing
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy.ndimage import distance_transform_edt
import OpenEXR, Imath
from dataset import HoleFillingDataset, _read_exr_channels, NUM_FACES
from model import AlphaUNet, HoleFillingUNet, split_alpha, split_output

LAMBDA_DEPTH = 1.0
LAMBDA_NORMAL = 1.0
LAMBDA_UV = 0.5
LAMBDA_MATID = 0.5
LAMBDA_ALPHA = 2.0
LAMBDA_RENDER = 0.5
RENDER_PROXY_WEIGHT = 1.0
RENDER_FINAL_WEIGHT = 0.0   # 已移除：简单渲染器无法匹配真实最终图像
ALPHA_ONLY_EPOCHS = 20

# Edge-aware loss weight parameters
EDGE_SCALE = 10.0
EDGE_DECAY_EXP = 2.0


def compute_sdf_weight(gt_alpha):
    """
    计算基于 SDF 的权重图（PyTorch 版本）。

    1. 检测边界（Sobel）
    2. 计算 SDF（到边界的距离）
    3. 全图归一化：[0, max_dist] → [0, 1]
    4. 非线性反幂映射：weight = EDGE_SCALE × (1 - normalized_dist)^decay_exp
    """
    device, dtype = gt_alpha.device, gt_alpha.dtype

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

    boundary = (grad_magnitude > 0.1).float()

    boundary_np = boundary.squeeze(1).cpu().numpy()  # [B, H, W]
    # 逐图计算 EDT，避免把 batch 维度当作 3D volume 处理
    dist_list = [distance_transform_edt(1 - boundary_np[i]) for i in range(boundary_np.shape[0])]
    dist_np = np.stack(dist_list, axis=0)

    max_dist = max(dist_np.max(), 1e-8)
    normalized_dist = dist_np / max_dist
    weight_np = EDGE_SCALE * np.power(1.0 - normalized_dist, EDGE_DECAY_EXP)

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
        'alpha_logits': alpha_mask,
        'alpha_prob': alpha_mask,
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


def compute_loss(main_pred, alpha_logits, gt, gt_final, view_dir, alpha_only=False):
    """
    main_pred   : main U-Net output [B, 7, H, W] — depth, normal, uv, matid
    alpha_logits: AlphaUNet output [B, 1, H, W] — raw alpha logits
    """
    main_parts = split_output(main_pred)
    alpha_parts = split_alpha(alpha_logits)
    parts = {**main_parts, **alpha_parts}

    gt_alpha = gt[:, 7:8]
    eps = 1e-6
    zero = main_pred.new_tensor(0.0)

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

        l_render_proxy = (torch.abs(pred_render - gt_render_proxy) * sdf_weight).sum() / (sdf_weight.sum() + eps)
        l_render_final = zero
        l_render = l_render_proxy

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


def _acc_metrics(sum_dict, m):
    if sum_dict is None:
        sum_dict = {k: 0.0 for k in m}
    for k in m:
        sum_dict[k] += m[k]
    return sum_dict


def _avg_metrics(sum_dict, n_batches):
    return {k: sum_dict[k] / n_batches for k in sum_dict}


def save_exr(path, arrays, channel_names):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    H, W = arrays[0].shape
    header = OpenEXR.Header(W, H)
    header['channels'] = {ch: Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)) for ch in channel_names}
    out = OpenEXR.OutputFile(path, header)
    out.writePixels({ch: arr.astype(np.float32).tobytes() for ch, arr in zip(channel_names, arrays)})
    out.close()


def generate_inference_frames(alpha_model, main_model, dataset_root, frame_ids_to_infer,
                              cam_params, device, out_dir):
    """Generate full-frame .exr outputs for a subset of validation frames."""
    alpha_model.eval()
    main_model.eval()

    for fid in frame_ids_to_infer:
        fs = str(fid)
        face_list = []
        for fi in range(NUM_FACES):
            fd = os.path.join(dataset_root, 'PerFace', 'Face_{}'.format(fi))
            depth  = _read_exr_channels(os.path.join(fd, 'Depth',    'Frame{}_Depth.exr'.format(fs)),    ['R'])
            normal = _read_exr_channels(os.path.join(fd, 'Normal',   'Frame{}_Normal.exr'.format(fs)),   ['R', 'G'])
            uv     = _read_exr_channels(os.path.join(fd, 'Material', 'Frame{}_Material.exr'.format(fs)), ['R', 'G'])
            alpha  = _read_exr_channels(os.path.join(fd, 'Alpha',    'Frame{}_Alpha.exr'.format(fs)),    ['R'])
            face_list.append(np.concatenate([depth, normal, uv, alpha], axis=0))
        face_input = np.concatenate(face_list, axis=0)
        H, W = face_input.shape[1], face_input.shape[2]
        vd = np.array(cam_params['view_dir'], dtype=np.float32)
        cam = np.zeros((5, H, W), dtype=np.float32)
        cam[0] = vd[0]; cam[1] = vd[1]; cam[2] = vd[2]
        cam[3] = float(cam_params['near']) / float(cam_params['far'])
        cam[4] = 1.0
        inp = np.concatenate([face_input, cam], axis=0)
        tensor = torch.from_numpy(inp[None]).to(device)

        with torch.no_grad():
            alpha_logits = alpha_model(tensor)
            main_pred = main_model(tensor)

        alpha_parts = split_alpha(alpha_logits)
        main_parts = split_output(main_pred)

        depth_np  = main_parts['depth'][0, 0].cpu().numpy()
        normal_np = main_parts['normal'][0].cpu().numpy()
        uv_np     = main_parts['uv'][0].cpu().numpy()
        matid_np  = main_parts['matid'][0, 0].cpu().numpy()
        alpha_np  = alpha_parts['alpha'][0, 0].cpu().numpy()
        alpha_np  = (alpha_np > 0.5).astype(np.float32)

        object_mask = alpha_np
        depth_np  = depth_np * object_mask
        normal_np = normal_np * object_mask[None, ...]
        uv_np     = uv_np * object_mask[None, ...]
        matid_np  = matid_np * object_mask

        save_exr(os.path.join(out_dir, 'Frame{}_Depth.exr'.format(fs)),
                 [depth_np, depth_np, depth_np], ['R', 'G', 'B'])
        save_exr(os.path.join(out_dir, 'Frame{}_Normal.exr'.format(fs)),
                 [normal_np[0], normal_np[1], normal_np[2]], ['R', 'G', 'B'])
        save_exr(os.path.join(out_dir, 'Frame{}_Material.exr'.format(fs)),
                 [uv_np[0], uv_np[1], matid_np], ['R', 'G', 'B'])
        save_exr(os.path.join(out_dir, 'Frame{}_Alpha.exr'.format(fs)),
                 [alpha_np], ['R'])

    print('  Generated {} inference frames -> {}'.format(len(frame_ids_to_infer), out_dir), flush=True)


def print_metrics(tr_avg, va_avg, ep, stage_name, tl, vl):
    print('Epoch', ep, 'stage', stage_name, 'train_total', round(tl, 6), 'val_total', round(vl, 6), flush=True)
    print('  [train] raw: depth={:.6f} normal={:.6f} uv={:.6f} matid={:.6f} alpha={:.6f} render={:.6f} (proxy={:.6f}, final={:.6f})'.format(
        tr_avg['depth'], tr_avg['normal'], tr_avg['uv'], tr_avg['matid'], tr_avg['alpha'],
        tr_avg['render'], tr_avg['render_proxy'], tr_avg['render_final']), flush=True)
    print('  [train] weighted (sum=total): d={:.6f} n={:.6f} uv={:.6f} mid={:.6f} a={:.6f} r={:.6f} sum={:.6f}'.format(
        tr_avg['w_depth'], tr_avg['w_normal'], tr_avg['w_uv'], tr_avg['w_matid'],
        tr_avg['w_alpha'], tr_avg['w_render'],
        tr_avg['w_depth'] + tr_avg['w_normal'] + tr_avg['w_uv'] + tr_avg['w_matid']
        + tr_avg['w_alpha'] + tr_avg['w_render']), flush=True)
    print('  [val]   raw: depth={:.6f} normal={:.6f} uv={:.6f} matid={:.6f} alpha={:.6f} render={:.6f} (proxy={:.6f}, final={:.6f})'.format(
        va_avg['depth'], va_avg['normal'], va_avg['uv'], va_avg['matid'], va_avg['alpha'],
        va_avg['render'], va_avg['render_proxy'], va_avg['render_final']), flush=True)
    print('  [val]   weighted: d={:.6f} n={:.6f} uv={:.6f} mid={:.6f} a={:.6f} r={:.6f} sum={:.6f}'.format(
        va_avg['w_depth'], va_avg['w_normal'], va_avg['w_uv'], va_avg['w_matid'],
        va_avg['w_alpha'], va_avg['w_render'],
        va_avg['w_depth'] + va_avg['w_normal'] + va_avg['w_uv'] + va_avg['w_matid']
        + va_avg['w_alpha'] + va_avg['w_render']), flush=True)


def train():
    DATASET_ROOT = r'C:/Project_source/datasetSun'
    GT_FINAL_ROOT = r'C:/Project_source/outputSun/Predicted_final/GT'
    SAVE_DIR = r'C:/Project_source/outputSun/checkpoints_unet_renderloss_alphaonly'
    os.makedirs(SAVE_DIR, exist_ok=True)

    RESUME_FROM_EPOCH = 40
    EXTEND_EPOCHS = 120

    cam_params = dict(view_dir=[0.0, 0.0, -1.0], near=0.01, far=100.0)
    PATCH, STRIDE, BATCH, EPOCHS, LR = 384, 128, 2, EXTEND_EPOCHS, 5e-5

    # ---- GPU 配置 ----
    if torch.cuda.is_available():
        DEVICE = torch.device('cuda')
        torch.backends.cudnn.benchmark = True
        print(f'GPU: {torch.cuda.get_device_name(0)}')
        print(f'CUDA version: {torch.version.cuda}, cuDNN: {torch.backends.cudnn.version()}')
        print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
    else:
        print('WARNING: CUDA not available, using CPU (training will be very slow)')
        print('torch.version.cuda:', torch.version.cuda)
        print('Please install a CUDA-compatible PyTorch: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121')
        DEVICE = torch.device('cpu')

    print('Device:', DEVICE)
    print('torch version:', torch.__version__)
    print('cuda available:', torch.cuda.is_available())
    print('Loss weights: depth={} normal={} uv={} matid={} alpha={} render={}'.format(
        LAMBDA_DEPTH, LAMBDA_NORMAL, LAMBDA_UV, LAMBDA_MATID, LAMBDA_ALPHA, LAMBDA_RENDER))
    print('Render mix: proxy={} final={} (final disabled)'.format(RENDER_PROXY_WEIGHT, RENDER_FINAL_WEIGHT))
    print('Alpha-only warmup epochs:', ALPHA_ONLY_EPOCHS)
    print('SDF loss weight: EDGE_SCALE={} DECAY_EXP={}'.format(EDGE_SCALE, EDGE_DECAY_EXP))

    full_ds = HoleFillingDataset(DATASET_ROOT, cam_params, patch_size=PATCH, stride=STRIDE,
                                 gt_final_root=GT_FINAL_ROOT)
    all_frame_ids = full_ds.frame_ids
    n_val_frames = max(1, int(len(all_frame_ids) * 0.1))
    val_frame_ids = all_frame_ids[-n_val_frames:]
    train_frame_ids = all_frame_ids[:-n_val_frames]

    # 增大缓存避免频繁读取 EXR（每帧 ~200MB，根据内存调整）
    tr_cache = min(30, len(train_frame_ids))
    va_cache = min(4, len(val_frame_ids))
    tr_ds = HoleFillingDataset(DATASET_ROOT, cam_params, patch_size=PATCH, stride=STRIDE,
                               frame_ids=train_frame_ids, cache_size=tr_cache,
                               gt_final_root=GT_FINAL_ROOT)
    va_ds = HoleFillingDataset(DATASET_ROOT, cam_params, patch_size=PATCH, stride=STRIDE,
                               frame_ids=val_frame_ids, cache_size=va_cache,
                               gt_final_root=GT_FINAL_ROOT)

    # Windows 下使用 spawn 上下文避免 DataLoader 卡死
    cpu_count = os.cpu_count() or 8
    num_workers = min(8, max(1, cpu_count - 1))
    mp_context = multiprocessing.get_context('spawn') if sys.platform == 'win32' else None
    print(f'DataLoader workers: {num_workers}{" (spawn)" if mp_context else ""}')

    tr_dl = DataLoader(tr_ds, batch_size=BATCH, shuffle=True,
                       num_workers=num_workers,
                       pin_memory=(DEVICE.type == 'cuda'),
                       persistent_workers=True,
                       prefetch_factor=2,
                       multiprocessing_context=mp_context)
    va_dl = DataLoader(va_ds, batch_size=BATCH, shuffle=False,
                       num_workers=num_workers,
                       pin_memory=(DEVICE.type == 'cuda'),
                       persistent_workers=True,
                       prefetch_factor=2,
                       multiprocessing_context=mp_context)

    print('Train frames:', len(train_frame_ids), ' Val frames:', len(val_frame_ids))
    print('Train patches:', len(tr_ds), ' Val patches:', len(va_ds))

    # ---- 双网络架构 ----
    alpha_model = AlphaUNet().to(DEVICE)
    main_model = HoleFillingUNet().to(DEVICE)

    alpha_opt = torch.optim.Adam(alpha_model.parameters(), lr=LR)
    main_opt = torch.optim.Adam(main_model.parameters(), lr=LR)
    alpha_sched = torch.optim.lr_scheduler.CosineAnnealingLR(alpha_opt, T_max=EPOCHS)
    main_sched = torch.optim.lr_scheduler.CosineAnnealingLR(main_opt, T_max=EPOCHS)

    print('AlphaUNet params: {:,}'.format(sum(p.numel() for p in alpha_model.parameters())))
    print('MainUNet  params: {:,}'.format(sum(p.numel() for p in main_model.parameters())))

    start_epoch = 1
    if RESUME_FROM_EPOCH is not None:
        alpha_ckpt = os.path.join(SAVE_DIR, 'epoch_{:03d}_alpha.pth'.format(RESUME_FROM_EPOCH))
        main_ckpt = os.path.join(SAVE_DIR, 'epoch_{:03d}_main.pth'.format(RESUME_FROM_EPOCH))
        if os.path.exists(alpha_ckpt):
            alpha_model.load_state_dict(torch.load(alpha_ckpt, map_location=DEVICE))
            for _ in range(RESUME_FROM_EPOCH):
                alpha_sched.step()
            print('Resumed AlphaUNet from', alpha_ckpt)
        if os.path.exists(main_ckpt):
            main_model.load_state_dict(torch.load(main_ckpt, map_location=DEVICE))
            for _ in range(RESUME_FROM_EPOCH):
                main_sched.step()
            print('Resumed MainUNet from', main_ckpt)
        start_epoch = RESUME_FROM_EPOCH + 1

    # 推理输出目录
    INFER_DIR = os.path.join(SAVE_DIR, 'inference')
    INFER_FRAME_IDS = val_frame_ids[:5]  # 取前5个验证帧

    # 立即生成一次（使用当前加载的checkpoint）
    print('Generating initial inference outputs (epoch {})...'.format(RESUME_FROM_EPOCH), flush=True)
    generate_inference_frames(alpha_model, main_model, DATASET_ROOT, INFER_FRAME_IDS,
                              cam_params, DEVICE,
                              os.path.join(INFER_DIR, 'epoch_{:03d}'.format(RESUME_FROM_EPOCH)))

    best_alpha = float('inf')
    best_full = float('inf')

    for ep in range(start_epoch, EPOCHS + 1):
        alpha_only = ep <= ALPHA_ONLY_EPOCHS
        stage_name = 'alpha_only' if alpha_only else 'full_gbuffer'

        if alpha_only:
            # ============ Phase 1: Alpha-only training ============
            alpha_model.train()

            tl = 0.0
            tr_sum = None
            n_tr = len(tr_dl)
            for batch_idx, (inp, gt, gt_final) in enumerate(tr_dl):
                inp = inp.to(DEVICE).contiguous()
                gt = gt.to(DEVICE).contiguous()
                gt_final = gt_final.to(DEVICE).contiguous()

                alpha_opt.zero_grad()
                alpha_logits = alpha_model(inp)
                dummy_main = torch.zeros(inp.shape[0], 7, inp.shape[2], inp.shape[3],
                                         device=DEVICE, dtype=inp.dtype)
                loss, m = compute_loss(dummy_main, alpha_logits, gt, gt_final,
                                       cam_params['view_dir'], alpha_only=True)
                loss.backward()
                alpha_opt.step()
                tl += loss.item()
                tr_sum = _acc_metrics(tr_sum, m)
                if batch_idx % 200 == 0:
                    print(f'  [epoch {ep}] train {batch_idx}/{n_tr} loss={loss.item():.4f} alpha={m["alpha"]:.4f}', flush=True)
            tl /= n_tr
            tr_avg = _avg_metrics(tr_sum, n_tr)

            alpha_model.eval()
            vl = 0.0
            va_sum = None
            n_va = len(va_dl)
            with torch.no_grad():
                for inp, gt, gt_final in va_dl:
                    inp = inp.to(DEVICE).contiguous()
                    gt = gt.to(DEVICE).contiguous()
                    gt_final = gt_final.to(DEVICE).contiguous()
                    alpha_logits = alpha_model(inp)
                    dummy_main = torch.zeros(inp.shape[0], 7, inp.shape[2], inp.shape[3],
                                             device=DEVICE, dtype=inp.dtype)
                    loss, m = compute_loss(dummy_main, alpha_logits, gt, gt_final,
                                           cam_params['view_dir'], alpha_only=True)
                    vl += loss.item()
                    va_sum = _acc_metrics(va_sum, m)
            vl /= n_va
            va_avg = _avg_metrics(va_sum, n_va)
            alpha_sched.step()

            print_metrics(tr_avg, va_avg, ep, stage_name, tl, vl)

            if ep % 20 == 0:
                print('Generating inference outputs...', flush=True)
                generate_inference_frames(alpha_model, main_model, DATASET_ROOT, INFER_FRAME_IDS,
                                          cam_params, DEVICE,
                                          os.path.join(INFER_DIR, 'epoch_{:03d}'.format(ep)))

            if ep % 5 == 0:
                torch.save(alpha_model.state_dict(),
                           os.path.join(SAVE_DIR, 'epoch_{:03d}_alpha.pth'.format(ep)))

            if vl < best_alpha:
                best_alpha = vl
                torch.save(alpha_model.state_dict(),
                           os.path.join(SAVE_DIR, 'best_alpha.pth'))
                print('  -> best alpha saved val', round(best_alpha, 4), flush=True)

        else:
            # ============ Phase 2: Full GBuffer training ============
            # AlphaUNet 冻结，仅用于提供 alpha mask
            alpha_model.eval()
            main_model.train()

            tl = 0.0
            tr_sum = None
            n_tr = len(tr_dl)
            for batch_idx, (inp, gt, gt_final) in enumerate(tr_dl):
                inp = inp.to(DEVICE).contiguous()
                gt = gt.to(DEVICE).contiguous()
                gt_final = gt_final.to(DEVICE).contiguous()

                with torch.no_grad():
                    alpha_logits = alpha_model(inp)

                main_opt.zero_grad()
                main_pred = main_model(inp)
                loss, m = compute_loss(main_pred, alpha_logits, gt, gt_final,
                                       cam_params['view_dir'], alpha_only=False)
                loss.backward()
                main_opt.step()
                tl += loss.item()
                tr_sum = _acc_metrics(tr_sum, m)
                if batch_idx % 200 == 0:
                    print(f'  [epoch {ep}] train {batch_idx}/{n_tr} loss={loss.item():.4f} alpha={m["alpha"]:.4f}', flush=True)
            tl /= n_tr
            tr_avg = _avg_metrics(tr_sum, n_tr)

            alpha_model.eval()
            main_model.eval()
            vl = 0.0
            va_sum = None
            with torch.no_grad():
                for inp, gt, gt_final in va_dl:
                    inp = inp.to(DEVICE).contiguous()
                    gt = gt.to(DEVICE).contiguous()
                    gt_final = gt_final.to(DEVICE).contiguous()
                    alpha_logits = alpha_model(inp)
                    main_pred = main_model(inp)
                    loss, m = compute_loss(main_pred, alpha_logits, gt, gt_final,
                                           cam_params['view_dir'], alpha_only=False)
                    vl += loss.item()
                    va_sum = _acc_metrics(va_sum, m)
            vl /= len(va_dl)
            va_avg = _avg_metrics(va_sum, len(va_dl))
            main_sched.step()

            print_metrics(tr_avg, va_avg, ep, stage_name, tl, vl)

            if ep % 20 == 0:
                print('Generating inference outputs...', flush=True)
                generate_inference_frames(alpha_model, main_model, DATASET_ROOT, INFER_FRAME_IDS,
                                          cam_params, DEVICE,
                                          os.path.join(INFER_DIR, 'epoch_{:03d}'.format(ep)))

            if ep % 5 == 0:
                torch.save(alpha_model.state_dict(),
                           os.path.join(SAVE_DIR, 'epoch_{:03d}_alpha.pth'.format(ep)))
                torch.save(main_model.state_dict(),
                           os.path.join(SAVE_DIR, 'epoch_{:03d}_main.pth'.format(ep)))

            if vl < best_full:
                best_full = vl
                torch.save(alpha_model.state_dict(),
                           os.path.join(SAVE_DIR, 'best_alpha.pth'))
                torch.save(main_model.state_dict(),
                           os.path.join(SAVE_DIR, 'best.pth'))
                torch.save(main_model.state_dict(),
                           os.path.join(SAVE_DIR, 'best_full.pth'))
                print('  -> best full saved val', round(best_full, 4), flush=True)


if __name__ == '__main__':
    train()
