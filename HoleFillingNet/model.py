import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        return x


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class AttentionGate(nn.Module):
    """
    Attention U-Net style gate: lets the decoder signal emphasize relevant skip features.
    F_int is capped to keep param count modest at the widest levels.
    """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, g, x):
        # g: decoder path (same spatial size as x after UpBlock align)
        # x: encoder skip
        return x * self.psi(F.relu(self.W_g(g) + self.W_x(x)))


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Conv2d(in_ch, skip_ch, 1, bias=False)
        f_int = max(min(skip_ch // 2, 128), 16)
        # self.gate = AttentionGate(F_g=skip_ch, F_l=skip_ch, F_int=f_int)
        self.conv = ConvBlock(skip_ch * 2, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.pad(x, [0, skip.shape[3] - x.shape[3], 0, skip.shape[2] - x.shape[2]])
        # skip = self.gate(x, skip)
        return self.conv(torch.cat([skip, x], dim=1))


class UNetBase(nn.Module):
    """Shared U-Net backbone. Subclass with different IN_CH/OUT_CH."""
    IN_CH = 41
    OUT_CH = 1

    def __init__(self, in_ch=None, out_ch=None, base=64):
        super().__init__()
        in_ch = in_ch or self.IN_CH
        out_ch = out_ch or self.OUT_CH
        b = base
        self.enc1 = ConvBlock(in_ch, b)
        self.enc2 = DownBlock(b, b * 2)
        self.enc3 = DownBlock(b * 2, b * 4)
        self.enc4 = DownBlock(b * 4, b * 8)
        self.neck = DownBlock(b * 8, b * 16)
        self.dec4 = UpBlock(b * 16, b * 8, b * 8)
        self.dec3 = UpBlock(b * 8, b * 4, b * 4)
        self.dec2 = UpBlock(b * 4, b * 2, b * 2)
        self.dec1 = UpBlock(b * 2, b, b)
        self.head = nn.Conv2d(b, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        n = self.neck(e4)
        d4 = self.dec4(n, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return self.head(d1)


class AlphaUNet(UNetBase):
    """Dedicated U-Net for alpha channel prediction. Outputs 1-channel alpha logits."""
    IN_CH = 41
    OUT_CH = 1


class HoleFillingUNet(UNetBase):
    """Main U-Net for GBuffer prediction (depth, normal, uv, matid — 7 channels, no alpha)."""
    IN_CH = 41
    OUT_CH = 7


def split_alpha(alpha_logits):
    """
    Process alpha logits from AlphaUNet [B, 1, H, W].

    `alpha_prob` keeps the continuous probability for BCE training.
    `alpha_hard` is a straight-through binary mask, so forward values are exactly 0/1.
    """
    alpha_prob = torch.sigmoid(alpha_logits)
    alpha_binary = (alpha_prob > 0.5).float()
    alpha_hard = alpha_binary + alpha_prob - alpha_prob.detach()

    return {
        'alpha_logits': alpha_logits,
        'alpha_prob': alpha_prob,
        'alpha_hard': alpha_hard,
        'alpha': alpha_hard,
    }


def split_output(pred):
    """
    Apply per-channel activations to main U-Net output [B, 7, H, W].
    ch 0   depth  : sigmoid -> [0, 1]
    ch 1-3 normal : tanh -> [-1, 1], L2-normalize to unit vector
    ch 4-5 uv     : sigmoid -> [0, 1]
    ch 6   matid  : sigmoid -> [0, 1]
    """
    return {
        'depth': torch.sigmoid(pred[:, 0:1]),
        'normal': F.normalize(torch.tanh(pred[:, 1:4]), dim=1, eps=1e-4),
        'uv': torch.sigmoid(pred[:, 4:6]),
        'matid': torch.sigmoid(pred[:, 6:7]),
    }
