import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, dropout_prob=0.0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(dropout_prob) if dropout_prob > 0 else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.drop(x)
        return x

class ResidualConvBlock(nn.Module):
    """
    2 x (Conv-BN-ReLU-[Dropout]) + residual shortcut.
    """
    def __init__(self, in_ch, out_ch, dropout_prob=0.0):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch, out_ch, k=3, s=1, p=1, dropout_prob=dropout_prob)
        self.conv2 = ConvBNReLU(out_ch, out_ch, k=3, s=1, p=1, dropout_prob=dropout_prob)
        self.proj  = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self.bn    = nn.BatchNorm2d(out_ch) if in_ch != out_ch else nn.Identity()
        self.act   = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.conv2(out)
        if not isinstance(self.proj, nn.Identity):
            identity = self.bn(self.proj(identity))
        out = out + identity
        return self.act(out)

class AttentionGate(nn.Module):
    """
    Classic Attention U-Net gate.
    Inputs:
      x: skip feature (high-res), channels Cx
      g: gating signal from decoder (low-res), channels Cg
    """
    def __init__(self, in_ch_x, in_ch_g, inter_ch):
        super().__init__()
        self.theta_x = nn.Conv2d(in_ch_x, inter_ch, kernel_size=2, stride=2, bias=False)
        self.phi_g   = nn.Conv2d(in_ch_g, inter_ch, kernel_size=1, bias=True)
        self.psi     = nn.Conv2d(inter_ch, 1, kernel_size=1, bias=True)
        self.bn_x    = nn.BatchNorm2d(inter_ch)
        self.bn_g    = nn.BatchNorm2d(inter_ch)

    def forward(self, x, g):
        # downsample skip to gating scale
        theta = self.bn_x(self.theta_x(x))          # [B, inter, H/2, W/2]
        phi   = self.bn_g(self.phi_g(g))            # [B, inter, H/2, W/2] (after upsample)
        if theta.shape[-2:] != phi.shape[-2:]:
            phi = F.interpolate(phi, size=theta.shape[-2:], mode="bilinear", align_corners=False)
        f = F.relu(theta + phi, inplace=True)
        psi = torch.sigmoid(self.psi(f))            # [B,1,H/2,W/2]
        psi = F.interpolate(psi, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x * psi

class Downsample(nn.Module):
    """Strided conv downsample then residual refinement."""
    def __init__(self, in_ch, out_ch, dropout_prob=0.0):
        super().__init__()
        self.down = ConvBNReLU(in_ch, out_ch, k=3, s=2, p=1, dropout_prob=0.0)
        self.res  = ResidualConvBlock(out_ch, out_ch, dropout_prob=dropout_prob)

    def forward(self, x):
        x = self.down(x)
        x = self.res(x)
        return x

class UpBlock(nn.Module):
    """
    Transposed-conv upsample -> attention-gated skip concat -> residual refine
    """
    def __init__(self, in_ch, skip_ch, out_ch, dropout_prob=0.0, use_attention=True):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.att  = AttentionGate(skip_ch, out_ch, inter_ch=max(out_ch // 2, 1)) if use_attention else None
        self.fuse = ResidualConvBlock(out_ch + skip_ch, out_ch, dropout_prob=dropout_prob)

    def forward(self, x, skip):
        x = self.up(x)
        # Fix potential off-by-one spatial mismatch
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        if self.att is not None:
            skip = self.att(skip, x)
        x = torch.cat([x, skip], dim=1)
        x = self.fuse(x)
        return x

class CrackSegNet(nn.Module):
    """
    Enhanced encoder-decoder with:
      - Residual conv blocks
      - Attention gates on skips
      - ConvTranspose2d upsampling
      - Dropout (configurable)
    Output: single-channel logits (use with BCEWithLogits + Dice)
    """
    def __init__(self, base_ch=32, dropout_prob=0.20, use_attention=True):
        super().__init__()
        d0 = dropout_prob * 0.3
        d1 = dropout_prob * 0.5
        d2 = dropout_prob * 0.7
        d3 = dropout_prob * 1.0
        d4 = dropout_prob * 1.2

        # Stem
        self.stem = ResidualConvBlock(3, base_ch, dropout_prob=d0)

        # Encoder
        self.enc1 = Downsample(base_ch,   base_ch*2, dropout_prob=d1)  # 1/2
        self.enc2 = Downsample(base_ch*2, base_ch*4, dropout_prob=d2)  # 1/4
        self.enc3 = Downsample(base_ch*4, base_ch*8, dropout_prob=d3)  # 1/8
        self.enc4 = Downsample(base_ch*8, base_ch*8, dropout_prob=d4)  # 1/16

        # Bottleneck refinement + dropout
        self.bottleneck = ResidualConvBlock(base_ch*8, base_ch*8, dropout_prob=d4)
        self.bottleneck_drop = nn.Dropout2d(dropout_prob*1.5 if dropout_prob>0 else 0.0)

        # Decoder (with attention)
        self.up3 = UpBlock(base_ch*8, base_ch*8, base_ch*8, dropout_prob=d3, use_attention=use_attention)
        self.up2 = UpBlock(base_ch*8, base_ch*4, base_ch*4, dropout_prob=d2, use_attention=use_attention)
        self.up1 = UpBlock(base_ch*4, base_ch*2, base_ch*2, dropout_prob=d1, use_attention=use_attention)
        self.up0 = UpBlock(base_ch*2, base_ch,   base_ch,   dropout_prob=d0, use_attention=use_attention)

        # Head
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # Encoder
        s0 = self.stem(x)      # [B, C, H, W]
        e1 = self.enc1(s0)     # 1/2
        e2 = self.enc2(e1)     # 1/4
        e3 = self.enc3(e2)     # 1/8
        e4 = self.enc4(e3)     # 1/16

        # Bottleneck
        b  = self.bottleneck(e4)
        b  = self.bottleneck_drop(b)

        # Decoder with attention-gated skips
        d3 = self.up3(b,  e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        d0 = self.up0(d1, s0)

        logits = self.head(d0)
        return logits


if __name__ == "__main__":
    model = CrackSegNet(base_ch=32, dropout_prob=0.25, use_attention=True)
    x = torch.randn(2, 3, 512, 512)
    y = model(x)
    print(y.shape)  # -> [2, 1, 512, 512]
