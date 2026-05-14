"""正确的边界权重计算：基于 SDF (Signed Distance Field)

核心思想：
1. 用 GT alpha 检测边界（alpha 从 0 变 1 的位置）
2. 计算每个像素到最近边界的距离
3. 距离越近，权重越大；距离越远，权重越小
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt

# ============ 参数 ============
EDGE_SCALE = 10.0       # 边界处（距离=0）的权重
EDGE_DECAY_EXP = 2.0    # 衰减指数（非线性控制，越大边界处越突出）
EDGE_MIN_WEIGHT = 0.0   # 最小权重（远处）

# 数据集路径
DATASET_ROOT = r'C:/Project_source/datasetSun'


def compute_boundary_mask(gt_alpha):
    """检测边界：alpha 值发生突变的位置"""
    # alpha 是二值的（0 或 1），边界在 0->1 或 1->0 的过渡处
    # 使用 Sobel 检测边缘
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    from scipy.ndimage import convolve
    grad_x = convolve(gt_alpha, sobel_x)
    grad_y = convolve(gt_alpha, sobel_y)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)

    # 边界处梯度不为 0
    boundary_mask = (grad_mag > 0.1).astype(np.float32)

    return boundary_mask


def compute_sdf_weight_numpy(gt_alpha, max_weight=EDGE_SCALE, decay_exp=EDGE_DECAY_EXP):
    """numpy 版本：计算基于 SDF 的权重

    1. 检测边界（Sobel）
    2. 计算 SDF（到边界的距离）
    3. 全图归一化：[0, max_dist] → [0, 1]
    4. 非线性反幂映射：weight = max_weight × (1 - normalized_dist)^decay_exp
       - decay_exp 越大，边界处权重越突出，远处衰减越快
    """
    H, W = gt_alpha.shape

    # 1. 检测边界
    boundary = compute_boundary_mask(gt_alpha)

    # 2. 计算距离变换：每个像素到最近边界的距离
    dist_to_boundary = distance_transform_edt(1 - boundary)

    # 3. 全图归一化
    max_dist = dist_to_boundary.max()
    normalized_dist = dist_to_boundary / max_dist if max_dist > 0 else dist_to_boundary

    # 4. 非线性反幂映射
    weight = max_weight * np.power(1.0 - normalized_dist, decay_exp)

    return weight, dist_to_boundary, boundary


def compute_sdf_weight_torch(gt_alpha, max_weight=EDGE_SCALE, decay_exp=EDGE_DECAY_EXP):
    """PyTorch 版本：用于训练时使用

    1. 检测边界
    2. 计算 SDF
    3. 全图归一化
    4. 非线性反幂映射：weight = max_weight × (1 - normalized_dist)^decay_exp
    """
    device = gt_alpha.device
    dtype = gt_alpha.dtype

    # 1. Sobel 边缘检测
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                           device=device, dtype=dtype).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                           device=device, dtype=dtype).view(1, 1, 3, 3)

    grad_x = F.conv2d(gt_alpha, sobel_x, padding=1)
    grad_y = F.conv2d(gt_alpha, sobel_y, padding=1)
    grad_mag = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)

    # 2. 边界 mask
    boundary = (grad_mag > 0.1).float()

    # 3. 距离变换
    boundary_np = boundary.squeeze().cpu().numpy()
    dist_np = distance_transform_edt(1 - boundary_np)

    # 4. 归一化 + 非线性反幂映射
    max_dist = dist_np.max()
    normalized_dist = dist_np / max_dist if max_dist > 0 else dist_np
    weight_np = max_weight * np.power(1.0 - normalized_dist, decay_exp)

    dist = torch.from_numpy(dist_np).to(device).unsqueeze(0).unsqueeze(0)
    weight = torch.from_numpy(weight_np).to(device).unsqueeze(0).unsqueeze(0)

    return weight, dist, boundary


def read_exr_channels(path, chs):
    import OpenEXR
    import Imath

    f = OpenEXR.InputFile(path)
    dw = f.header()['dataWindow']
    H = dw.max.y - dw.min.y + 1
    W = dw.max.x - dw.min.x + 1
    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    out = []
    for ch in chs:
        raw = f.channel(ch, pt)
        out.append(np.frombuffer(raw, dtype=np.float32).reshape(H, W))
    f.close()
    arr = np.stack(out, axis=0)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def load_real_gt_alpha(frame_id):
    alpha_path = os.path.join(DATASET_ROOT, 'GT', 'Alpha', f'Frame{frame_id}_Alpha.exr')
    alpha_raw = read_exr_channels(alpha_path, ['R'])
    alpha = (alpha_raw > 0.5).astype(np.float32)
    return alpha.squeeze()


def visualize_sdf_weight():
    """可视化 SDF 权重"""
    print("Loading GT Alpha...")
    main_fid = 10
    gt_alpha = load_real_gt_alpha(main_fid)
    gt_alpha_tensor = torch.from_numpy(gt_alpha).unsqueeze(0).unsqueeze(0).float()

    print(f"Image size: {gt_alpha.shape}")

    # 计算 SDF 权重
    print("Computing SDF-based weight...")
    weight, dist, boundary = compute_sdf_weight_torch(gt_alpha_tensor)

    weight = weight.squeeze().numpy()
    dist = dist.squeeze().numpy()
    boundary = boundary.squeeze().numpy()

    scan_y = gt_alpha.shape[0] // 2
    x = np.arange(gt_alpha.shape[1])

    # ========== 图1: 主可视化 ==========
    fig1, axes1 = plt.subplots(2, 4, figsize=(18, 8))

    # GT Alpha
    axes1[0, 0].imshow(gt_alpha, cmap='gray', vmin=0, vmax=1)
    axes1[0, 0].axhline(y=scan_y, color='r', linestyle='--', alpha=0.7)
    axes1[0, 0].set_title('GT Alpha', fontsize=12)
    axes1[0, 0].axis('off')

    # 边界检测
    axes1[0, 1].imshow(boundary, cmap='gray', vmin=0, vmax=1)
    axes1[0, 1].set_title('Boundary Mask', fontsize=12)
    axes1[0, 1].axis('off')

    # SDF 距离场
    im_dist = axes1[0, 2].imshow(dist, cmap='viridis')
    axes1[0, 2].set_title('SDF Distance (to boundary)', fontsize=12)
    axes1[0, 2].axis('off')
    plt.colorbar(im_dist, ax=axes1[0, 2], fraction=0.046)

    # SDF 权重
    im_weight = axes1[0, 3].imshow(weight, cmap='hot')
    axes1[0, 3].set_title(f'SDF Weight\n(max={EDGE_SCALE}, min={weight.min():.1f})', fontsize=12)
    axes1[0, 3].axis('off')
    plt.colorbar(im_weight, ax=axes1[0, 3], fraction=0.046)

    # 1D 扫描
    axes1[1, 0].plot(x, gt_alpha[scan_y], 'b-', linewidth=2)
    axes1[1, 0].set_title(f'GT Alpha at y={scan_y}', fontsize=12)
    axes1[1, 0].set_ylabel('Alpha')
    axes1[1, 0].set_ylim(-0.1, 1.1)
    axes1[1, 0].grid(True, alpha=0.3)

    axes1[1, 1].plot(x, dist[scan_y], 'g-', linewidth=2)
    axes1[1, 1].set_title(f'SDF Distance at y={scan_y}', fontsize=12)
    axes1[1, 1].set_ylabel('Distance')
    axes1[1, 1].grid(True, alpha=0.3)

    axes1[1, 2].plot(x, weight[scan_y], 'r-', linewidth=2)
    axes1[1, 2].axhline(y=EDGE_SCALE, color='orange', linestyle='--', alpha=0.7, label=f'Max={EDGE_SCALE}')
    axes1[1, 2].axhline(y=0, color='gray', linestyle='--', alpha=0.7, label='Zero line')
    axes1[1, 2].set_title(f'SDF Weight at y={scan_y}', fontsize=12)
    axes1[1, 2].set_ylabel('Weight')
    axes1[1, 2].set_ylim(0, EDGE_SCALE + 0.5)
    axes1[1, 2].legend()
    axes1[1, 2].grid(True, alpha=0.3)

    # Alpha + 权重叠加
    axes1[1, 3].imshow(gt_alpha, cmap='gray', vmin=0, vmax=1, alpha=0.5)
    im_overlay = axes1[1, 3].imshow(weight, cmap='hot', vmin=EDGE_MIN_WEIGHT, vmax=EDGE_SCALE, alpha=0.5)
    axes1[1, 3].set_title('Alpha + Weight Overlay', fontsize=12)
    axes1[1, 3].axis('off')

    plt.tight_layout()
    plt.savefig('sdf_weight_visualization.png', dpi=150, bbox_inches='tight')
    print('Saved to sdf_weight_visualization.png')

    # ========== 图2: 不同 max_weight 对比 ==========
    fig2, axes2 = plt.subplots(2, 4, figsize=(18, 8))

    max_weights = [1.0, 2.0, 3.0, 5.0]

    for i, mw in enumerate(max_weights):
        weight_i, dist_i, _ = compute_sdf_weight_numpy(gt_alpha, max_weight=mw)

        axes2[0, i].imshow(weight_i, cmap='hot')
        axes2[0, i].set_title(f'max_weight={mw}', fontsize=11)
        axes2[0, i].axis('off')

        axes2[1, i].plot(x, weight_i[scan_y], 'r-', linewidth=1.5)
        axes2[1, i].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        axes2[1, i].grid(True, alpha=0.3)

    plt.suptitle('Different max_weight (SDF inverse linear mapping)', fontsize=14)
    plt.tight_layout()
    plt.savefig('sdf_weight_radius_comparison.png', dpi=150, bbox_inches='tight')
    print('Saved to sdf_weight_radius_comparison.png')

    # ========== 统计信息 ==========
    print("\n=== Statistics ===")
    print(f"SDF Weight range: [{weight.min():.4f}, {weight.max():.4f}]")
    print(f"SDF Weight mean: {weight.mean():.4f}")
    print(f"Distance range: [{dist.min():.2f}, {dist.max():.2f}]")
    print(f"max_weight = {EDGE_SCALE}, 权重直接 = {EDGE_SCALE} - distance")

    # 权重分布（不 clamp）
    print(f"\nWeight distribution (no clamp):")
    print(f"  Positive weight (> 1.0): {(weight > 1.0).mean()*100:.2f}%")
    print(f"  Near boundary (weight > 0.0): {(weight > 0.0).mean()*100:.2f}%")
    print(f"  Negative weight (weight < 0.0): {(weight < 0.0).mean()*100:.2f}%")


if __name__ == '__main__':
    visualize_sdf_weight()
