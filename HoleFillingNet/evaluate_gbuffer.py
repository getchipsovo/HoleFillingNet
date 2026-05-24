import argparse
import csv
import os
import numpy as np
import OpenEXR
import Imath
import torch
import torch.nn.functional as F


def _read_exr_channels(path: str, chs: list[str]) -> np.ndarray:
    f = OpenEXR.InputFile(path)
    dw = f.header()['dataWindow']
    h = dw.max.y - dw.min.y + 1
    w = dw.max.x - dw.min.x + 1
    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    out = []
    for ch in chs:
        raw = f.channel(ch, pt)
        out.append(np.frombuffer(raw, dtype=np.float32).reshape(h, w))
    f.close()
    return np.stack(out, axis=0)


def load_gbuffer_frame(root: str, frame_id: int) -> torch.Tensor:
    fs = str(frame_id)

    depth = _read_exr_channels(
        os.path.join(root, 'Depth', f'Frame{fs}_Depth.exr'), ['R'])

    normal = _read_exr_channels(
        os.path.join(root, 'Normal', f'Frame{fs}_Normal.exr'), ['R', 'G', 'B'])

    material = _read_exr_channels(
        os.path.join(root, 'Material', f'Frame{fs}_Material.exr'), ['R', 'G', 'B'])
    uv = material[:2]
    matid = material[2:3]

    alpha_raw = _read_exr_channels(
        os.path.join(root, 'Alpha', f'Frame{fs}_Alpha.exr'), ['R'])
    alpha = np.clip(alpha_raw, 0.0, 1.0)

    gbuffer = np.concatenate([depth, normal, uv, matid, alpha], axis=0).astype(np.float32)
    return torch.from_numpy(gbuffer).unsqueeze(0)


def compute_gbuffer_loss(pred: torch.Tensor, gt: torch.Tensor):
    pred = pred.float()
    gt = gt.float()

    gt_alpha = (gt[:, 7:8] > 0.5).float()
    pred_alpha = pred[:, 7:8].clamp(0.0, 1.0)
    mask = gt_alpha
    eps = 1e-6

    pred_normal = F.normalize(pred[:, 1:4], dim=1)
    gt_normal = F.normalize(gt[:, 1:4], dim=1)

    l_depth = (torch.abs(pred[:, 0:1] - gt[:, 0:1]) * mask).sum() / (mask.sum() + eps)
    cos = (pred_normal * gt_normal).sum(dim=1, keepdim=True).clamp(-1, 1)
    l_normal = ((1.0 - cos) * mask).sum() / (mask.sum() + eps)
    l_uv = (torch.abs(pred[:, 4:6] - gt[:, 4:6]) * mask).sum() / (mask.sum() + eps)
    l_matid = (torch.abs(pred[:, 6:7] - gt[:, 6:7]) * mask).sum() / (mask.sum() + eps)
    l_alpha = F.binary_cross_entropy(pred_alpha, gt_alpha)

    total = 1.0 * l_depth + 1.0 * l_normal + 0.5 * l_uv + 0.5 * l_matid + 2.0 * l_alpha
    return total, {
        'depth': float(l_depth.item()),
        'normal': float(l_normal.item()),
        'uv': float(l_uv.item()),
        'matid': float(l_matid.item()),
        'alpha': float(l_alpha.item()),
        'w_depth': float((1.0 * l_depth).item()),
        'w_normal': float((1.0 * l_normal).item()),
        'w_uv': float((0.5 * l_uv).item()),
        'w_matid': float((0.5 * l_matid).item()),
        'w_alpha': float((2.0 * l_alpha).item()),
        'total': float(total.item()),
    }


def frame_exists(root: str, frame_id: int) -> bool:
    fs = str(frame_id)
    paths = [
        os.path.join(root, 'Depth', f'Frame{fs}_Depth.exr'),
        os.path.join(root, 'Normal', f'Frame{fs}_Normal.exr'),
        os.path.join(root, 'Material', f'Frame{fs}_Material.exr'),
        os.path.join(root, 'Alpha', f'Frame{fs}_Alpha.exr'),
    ]
    return all(os.path.exists(p) for p in paths)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt_root', required=True, help='GT gbuffer root with Depth/Normal/Material/Alpha subdirs')
    parser.add_argument('--pred_root', required=True, help='Pred gbuffer root with Depth/Normal/Material/Alpha subdirs')
    parser.add_argument('--out_dir', required=True, help='Metrics output directory')
    parser.add_argument('--start', type=int, default=1)
    parser.add_argument('--end', type=int, default=99)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    for fid in range(args.start, args.end + 1):
        if not frame_exists(args.gt_root, fid) or not frame_exists(args.pred_root, fid):
            continue

        gt = load_gbuffer_frame(args.gt_root, fid)
        pred = load_gbuffer_frame(args.pred_root, fid)
        _, metrics = compute_gbuffer_loss(pred, gt)

        row = {'frame': f'Frame{fid}', **metrics}
        rows.append(row)
        print(
            row['frame'],
            'depth=', row['depth'],
            'normal=', row['normal'],
            'uv=', row['uv'],
            'matid=', row['matid'],
            'alpha=', row['alpha'],
            'total=', row['total'],
        )

    csv_path = os.path.join(args.out_dir, 'metrics.csv')
    summary_path = os.path.join(args.out_dir, 'summary.txt')

    if rows:
        keys = ['frame', 'depth', 'normal', 'uv', 'matid', 'alpha', 'w_depth', 'w_normal', 'w_uv', 'w_matid', 'w_alpha', 'total']
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)

        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(f'frames={len(rows)}\n')
            for key in keys[1:]:
                vals = np.array([r[key] for r in rows], dtype=np.float64)
                f.write(f'{key}: mean={vals.mean():.6f}, std={vals.std():.6f}\n')

    print('saved:', csv_path)
    print('saved:', summary_path)


if __name__ == '__main__':
    main()
