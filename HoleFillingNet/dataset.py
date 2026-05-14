import os
import re
from collections import OrderedDict
import numpy as np
import torch
from torch.utils.data import Dataset
import OpenEXR
import Imath

NUM_FACES = 6          # HEX_COUNT=1, 6 faces per impostor
FACE_CHANNELS = 6      # depth(1) + normal_xy(2) + uv(2) + alpha(1)
CAM_CHANNELS = 5       # view_dir(3) + near(1) + far(1)
TOTAL_IN_CHANNELS = NUM_FACES * FACE_CHANNELS + CAM_CHANNELS  # 41
TOTAL_OUT_CHANNELS = 8  # depth(1)+normal_xyz(3)+uv(2)+matid(1)+alpha(1)
FINAL_CHANNELS = 3


def _read_exr_channels(path: str, chs: list) -> np.ndarray:
    """Read named channels from EXR. Returns float32 [len(chs), H, W]."""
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


class HoleFillingDataset(Dataset):
    """
    Loads per-face warped GBuffer + camera params as input,
    GT GBuffer as supervision target, and GT final render image.

    Input  (41 ch per pixel):
        6 faces x [depth(1), normal_xy(2), uv(2), alpha(1)] = 36 ch
        camera  : [view_dir_x, view_dir_y, view_dir_z, near, far] = 5 ch

    Output:
        gt       : 8 ch = depth(1) + normal_xyz(3) + uv(2) + matid(1) + alpha(1)
        gt_final : 3 ch = final rendered RGB
    """

    def __init__(self, dataset_root: str, cam_params: dict,
                 patch_size: int = 256, stride: int = 128,
                 img_h: int = 1024, img_w: int = 1024,
                 frame_ids=None, cache_size: int = 8,
                 gt_final_root: str | None = None):
        """
        Args:
            dataset_root : e.g. 'E:/ocr/datasetSun'
            cam_params   : {'view_dir': [x,y,z], 'near': float, 'far': float}
                           Per-frame camera should ideally come from a JSON;
                           using a fixed camera here for simplicity.
            patch_size   : spatial crop size for training patches
            stride       : patch extraction stride
            frame_ids    : optional subset of frames used by this dataset split
            cache_size   : number of decoded frames cached in memory per worker
            gt_final_root: directory containing Frame{fid}_Final.exr
        """
        self.root = dataset_root
        self.patch_size = patch_size
        self.cam_params = cam_params
        self.img_h = img_h
        self.img_w = img_w
        self.cache_size = cache_size
        self.gt_final_root = gt_final_root
        self._frame_cache = OrderedDict()

        # Discover frame IDs from GT/Depth directory
        gt_depth_dir = os.path.join(dataset_root, 'GT', 'Depth')
        pattern = re.compile(r'Frame(\d+)_Depth\.exr')
        discovered_ids = sorted([
            int(m.group(1))
            for fname in os.listdir(gt_depth_dir)
            for m in [pattern.match(fname)] if m
        ])
        if gt_final_root is not None:
            discovered_ids = [
                fid for fid in discovered_ids
                if os.path.exists(os.path.join(gt_final_root, f'Frame{fid}_Final.exr'))
            ]
        self.frame_ids = discovered_ids if frame_ids is None else sorted([
            fid for fid in frame_ids
            if gt_final_root is None or os.path.exists(os.path.join(gt_final_root, f'Frame{fid}_Final.exr'))
        ])

        # Build list of (frame_id, row, col) patch indices
        self.patches = []
        for fid in self.frame_ids:
            for r in range(0, img_h - patch_size + 1, stride):
                for c in range(0, img_w - patch_size + 1, stride):
                    self.patches.append((fid, r, c))

    def __len__(self):
        return len(self.patches)

    def _get_cached_frame(self, fid: int):
        """LRU cache so one decoded frame can serve many patches."""
        if fid in self._frame_cache:
            self._frame_cache.move_to_end(fid)
            return self._frame_cache[fid]

        frame = self._load_frame(fid)
        self._frame_cache[fid] = frame
        self._frame_cache.move_to_end(fid)
        if len(self._frame_cache) > self.cache_size:
            self._frame_cache.popitem(last=False)
        return frame

    def _load_frame(self, fid: int):
        """Load all input and GT channels for frame fid.
        Returns (input [41,H,W], gt [8,H,W], gt_final [3,H,W]) as float32 numpy arrays."""
        root = self.root
        fs = str(fid)
        H, W = self.img_h, self.img_w

        # ---------- Per-face input (36 ch) ----------
        face_list = []
        for fi in range(NUM_FACES):
            fd = os.path.join(root, 'PerFace', f'Face_{fi}')

            depth  = _read_exr_channels(
                os.path.join(fd, 'Depth',    f'Frame{fs}_Depth.exr'),    ['R'])
            normal = _read_exr_channels(
                os.path.join(fd, 'Normal',   f'Frame{fs}_Normal.exr'),   ['R', 'G'])
            uv     = _read_exr_channels(
                os.path.join(fd, 'Material', f'Frame{fs}_Material.exr'), ['R', 'G'])
            alpha  = _read_exr_channels(
                os.path.join(fd, 'Alpha',    f'Frame{fs}_Alpha.exr'),    ['R'])

            face_list.append(np.concatenate([depth, normal, uv, alpha], axis=0))

        face_input = np.concatenate(face_list, axis=0)

        # ---------- Camera params (5 ch, broadcast) ----------
        vd = np.array(self.cam_params['view_dir'], dtype=np.float32)
        near = float(self.cam_params['near'])
        far  = float(self.cam_params['far'])
        cam = np.zeros((5, H, W), dtype=np.float32)
        cam[0] = vd[0]; cam[1] = vd[1]; cam[2] = vd[2]
        cam[3] = near / far;  cam[4] = 1.0
        inp = np.concatenate([face_input, cam], axis=0)

        # ---------- GT (8 ch) ----------
        gt_depth = _read_exr_channels(
            os.path.join(root, 'GT', 'Depth',    f'Frame{fs}_Depth.exr'),    ['R'])

        gt_normal = _read_exr_channels(
            os.path.join(root, 'GT', 'Normal',   f'Frame{fs}_Normal.exr'),   ['R', 'G', 'B'])
        # GT normal EXR is already in [-1, 1], do not remap.

        gt_mat = _read_exr_channels(
            os.path.join(root, 'GT', 'Material', f'Frame{fs}_Material.exr'), ['R', 'G', 'B'])
        gt_uv    = gt_mat[:2]
        gt_matid = gt_mat[2:3]

        gt_alpha_raw = _read_exr_channels(
            os.path.join(root, 'GT', 'Alpha',    f'Frame{fs}_Alpha.exr'),    ['R'])
        gt_alpha = (gt_alpha_raw > 0.5).astype(np.float32)

        gt = np.concatenate([gt_depth, gt_normal, gt_uv, gt_matid, gt_alpha], axis=0)

        if self.gt_final_root is None:
            raise ValueError('gt_final_root must be provided for render supervision')
        gt_final = _read_exr_channels(
            os.path.join(self.gt_final_root, f'Frame{fs}_Final.exr'), ['R', 'G', 'B'])

        return inp.astype(np.float32), gt.astype(np.float32), gt_final.astype(np.float32)

    def __getitem__(self, idx):
        fid, r, c = self.patches[idx]
        inp, gt, gt_final = self._get_cached_frame(fid)
        p = self.patch_size
        return (
            torch.from_numpy(inp[:, r:r+p, c:c+p].copy()),
            torch.from_numpy(gt[:, r:r+p, c:c+p].copy()),
            torch.from_numpy(gt_final[:, r:r+p, c:c+p].copy()),
        )
