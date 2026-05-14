import os
import time
import numpy as np
import torch
import OpenEXR, Imath
from model import AlphaUNet, HoleFillingUNet, split_alpha, split_output
from dataset import _read_exr_channels, NUM_FACES, CAM_CHANNELS


def save_exr(path, arrays, channel_names):
    import struct
    os.makedirs(os.path.dirname(path), exist_ok=True)
    H, W = arrays[0].shape
    header = OpenEXR.Header(W, H)
    header['channels'] = {ch: Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)) for ch in channel_names}
    out = OpenEXR.OutputFile(path, header)
    out.writePixels({ch: arr.astype(np.float32).tobytes() for ch, arr in zip(channel_names, arrays)})
    out.close()


def infer_frame(alpha_model, main_model, dataset_root, frame_id, cam_params, device, out_dir):
    t_frame0 = time.perf_counter()
    root = dataset_root
    fs   = str(frame_id)
    face_list = []
    for fi in range(NUM_FACES):
        fd = os.path.join(root, 'PerFace', 'Face_{}'.format(fi))
        depth  = _read_exr_channels(os.path.join(fd, 'Depth',    'Frame{}_Depth.exr'.format(fs)),    ['R'])
        normal = _read_exr_channels(os.path.join(fd, 'Normal',   'Frame{}_Normal.exr'.format(fs)),   ['R', 'G'])
        uv     = _read_exr_channels(os.path.join(fd, 'Material', 'Frame{}_Material.exr'.format(fs)), ['R', 'G'])
        alpha  = _read_exr_channels(os.path.join(fd, 'Alpha',    'Frame{}_Alpha.exr'.format(fs)),    ['R'])
        face_list.append(np.concatenate([depth, normal, uv, alpha], axis=0))
    face_input = np.concatenate(face_list, axis=0)  # 36xHxW
    H, W = face_input.shape[1], face_input.shape[2]
    vd = np.array(cam_params['view_dir'], dtype=np.float32)
    cam = np.zeros((5, H, W), dtype=np.float32)
    cam[0]=vd[0]; cam[1]=vd[1]; cam[2]=vd[2]
    cam[3]=float(cam_params['near']) / float(cam_params['far'])
    cam[4]=1.0
    inp = np.concatenate([face_input, cam], axis=0)  # 41xHxW
    tensor = torch.from_numpy(inp[None]).to(device)  # 1x41xHxW
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_fwd0 = time.perf_counter()

    with torch.no_grad():
        alpha_logits = alpha_model(tensor)
        main_pred = main_model(tensor)

    if device.type == 'cuda':
        torch.cuda.synchronize()
    forward_ms = (time.perf_counter() - t_fwd0) * 1000.0

    alpha_parts = split_alpha(alpha_logits)
    main_parts = split_output(main_pred)

    os.makedirs(out_dir, exist_ok=True)

    depth_np  = main_parts['depth'][0, 0].cpu().numpy()
    normal_np = main_parts['normal'][0].cpu().numpy()  # 3xHxW
    uv_np     = main_parts['uv'][0].cpu().numpy()      # 2xHxW
    matid_np  = main_parts['matid'][0, 0].cpu().numpy()
    alpha_np  = alpha_parts['alpha'][0, 0].cpu().numpy()
    alpha_np = (alpha_np > 0.5).astype(np.float32)

    # Match training convention: alpha > 0.5 means object-present.
    object_mask = alpha_np  # HxW
    depth_np = depth_np * object_mask
    normal_np = normal_np * object_mask[None, ...]
    uv_np = uv_np * object_mask[None, ...]
    matid_np = matid_np * object_mask

    save_exr(os.path.join(out_dir, 'Frame{}_Depth.exr'.format(fs)),
             [depth_np, depth_np, depth_np], ['R', 'G', 'B'])
    save_exr(os.path.join(out_dir, 'Frame{}_Normal.exr'.format(fs)),
             [normal_np[0], normal_np[1], normal_np[2]], ['R','G','B'])
    save_exr(os.path.join(out_dir, 'Frame{}_Material.exr'.format(fs)),
             [uv_np[0], uv_np[1], matid_np], ['R','G','B'])
    save_exr(os.path.join(out_dir, 'Frame{}_Alpha.exr'.format(fs)),
             [alpha_np], ['R'])
    full_ms = (time.perf_counter() - t_frame0) * 1000.0
    print('Frame {} forward {:.2f} ms, full {:.2f} ms (load+infer+save) -> {}'.format(
        frame_id, forward_ms, full_ms, out_dir))


def main():
    ALPHA_CKPT   = r'C:/Project_source/outputSun/checkpoints_unet_renderloss_alphaonly/best_alpha.pth'
    MAIN_CKPT    = r'C:/Project_source/outputSun/checkpoints_unet_renderloss_alphaonly/best.pth'
    DATASET_ROOT = r'C:/Project_source/datasetSun'
    OUT_DIR      = r'C:/Project_source/outputSun/Predicted_unet_renderloss_alphaonly'
    cam_params   = dict(view_dir=[0.0, 0.0, -1.0], near=0.01, far=100.0)

    if torch.cuda.is_available():
        DEVICE = torch.device('cuda')
        torch.backends.cudnn.benchmark = True
        print('GPU:', torch.cuda.get_device_name(0))
    else:
        DEVICE = torch.device('cpu')
        print('WARNING: CUDA not available, using CPU')

    print('Device:', DEVICE)

    alpha_model = AlphaUNet().to(DEVICE)
    main_model = HoleFillingUNet().to(DEVICE)

    alpha_model.load_state_dict(torch.load(ALPHA_CKPT, map_location=DEVICE))
    main_model.load_state_dict(torch.load(MAIN_CKPT, map_location=DEVICE))

    alpha_model.eval()
    main_model.eval()

    print('Alpha model loaded from', ALPHA_CKPT)
    print('Main model loaded from', MAIN_CKPT)

    for fid in range(1, 100):
        try:
            infer_frame(alpha_model, main_model, DATASET_ROOT, fid, cam_params, DEVICE, OUT_DIR)
        except FileNotFoundError:
            print('Frame', fid, 'not found, skipping')


if __name__ == '__main__':
    main()
