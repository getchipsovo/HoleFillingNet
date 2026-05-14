import argparse
import csv
import os
import numpy as np
import OpenEXR
import Imath
import torch
import lpips


def read_exr_rgb(path: str) -> np.ndarray:
    f = OpenEXR.InputFile(path)
    dw = f.header()['dataWindow']
    h = dw.max.y - dw.min.y + 1
    w = dw.max.x - dw.min.x + 1
    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    ch = f.header().get('channels', {})

    if 'R' in ch and 'G' in ch and 'B' in ch:
        r = np.frombuffer(f.channel('R', pt), dtype=np.float32).reshape(h, w)
        g = np.frombuffer(f.channel('G', pt), dtype=np.float32).reshape(h, w)
        b = np.frombuffer(f.channel('B', pt), dtype=np.float32).reshape(h, w)
        f.close()
        return np.stack([r, g, b], axis=-1)

    r = np.frombuffer(f.channel('R', pt), dtype=np.float32).reshape(h, w)
    f.close()
    return np.stack([r, r, r], axis=-1)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def tonemap(x: np.ndarray) -> np.ndarray:
    y = x / (1.0 + x)
    y = np.clip(y, 0.0, 1.0) ** (1.0 / 2.2)
    return y


def to_lpips_tensor(x: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
    t = t * 2.0 - 1.0
    return t.to(device)


def evaluate_pair(gt_path: str, pred_path: str, loss_fn, device: torch.device, frame_name: str):
    gt = read_exr_rgb(gt_path)
    pr = read_exr_rgb(pred_path)

    mse_value = mse(gt, pr)

    gt_tm = tonemap(np.maximum(gt, 0.0))
    pr_tm = tonemap(np.maximum(pr, 0.0))
    gt_lpips = to_lpips_tensor(gt_tm, device)
    pr_lpips = to_lpips_tensor(pr_tm, device)

    with torch.no_grad():
        lpips_value = float(loss_fn(gt_lpips, pr_lpips).item())

    return {
        'frame': frame_name,
        'mse': mse_value,
        'lpips': lpips_value,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt_dir', required=True, help='GT final EXR directory')
    parser.add_argument('--pred_dir', required=True, help='Pred final EXR directory')
    parser.add_argument('--out_dir', required=True, help='metrics output directory')
    parser.add_argument('--pattern', default='Frame{}_Final.exr', help='filename pattern')
    parser.add_argument('--start', type=int, default=1)
    parser.add_argument('--end', type=int, default=100)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loss_fn = lpips.LPIPS(net='alex').to(device)
    loss_fn.eval()

    rows = []
    for fid in range(args.start, args.end + 1):
        name = f'Frame{fid}'
        gt_path = os.path.join(args.gt_dir, args.pattern.format(fid))
        pr_path = os.path.join(args.pred_dir, args.pattern.format(fid))

        if not (os.path.exists(gt_path) and os.path.exists(pr_path)):
            continue

        row = evaluate_pair(gt_path, pr_path, loss_fn, device, name)
        rows.append(row)
        print(name, 'done', 'mse=', row['mse'], 'lpips=', row['lpips'])

    csv_path = os.path.join(args.out_dir, 'metrics.csv')
    if rows:
        keys = ['frame', 'mse', 'lpips']
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

        summary_path = os.path.join(args.out_dir, 'summary.txt')
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(f'frames={len(rows)}\n')
            mse_vals = np.array([r['mse'] for r in rows], dtype=np.float64)
            lpips_vals = np.array([r['lpips'] for r in rows], dtype=np.float64)
            f.write(f'mse: mean={mse_vals.mean():.6f}, std={mse_vals.std():.6f}\n')
            f.write(f'lpips: mean={lpips_vals.mean():.6f}, std={lpips_vals.std():.6f}\n')

    print('saved:', csv_path)


if __name__ == '__main__':
    main()
