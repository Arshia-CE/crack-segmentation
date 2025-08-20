import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class EncoderBlock(nn.Module):
    """Downsample by stride=2 conv, then refine."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.down = ConvBNReLU(in_ch, out_ch, k=3, s=2, p=1)
        self.ref  = ConvBNReLU(out_ch, out_ch, k=3, s=1, p=1)

    def forward(self, x):
        x = self.down(x)
        x = self.ref(x)
        return x

class DecoderBlock(nn.Module):
    """Upsample (bilinear) + concatenate skip + 2 convs."""
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch + skip_ch, out_ch, k=3, s=1, p=1)
        self.conv2 = ConvBNReLU(out_ch, out_ch, k=3, s=1, p=1)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x

class CrackSegNet(nn.Module):
    """
    Simple encoder-decoder with 4 scales, skip connections, and 1-channel logits.
    Input:  [B, 3, H, W]
    Output: [B, 1, H, W] (raw logits; apply sigmoid at eval/inference)
    """
    def __init__(self, base_ch=32):
        super().__init__()
        # stem
        self.stem1 = ConvBNReLU(3, base_ch)
        self.stem2 = ConvBNReLU(base_ch, base_ch)

        # encoder
        self.enc1 = EncoderBlock(base_ch, base_ch*2)   # 1/2
        self.enc2 = EncoderBlock(base_ch*2, base_ch*4) # 1/4
        self.enc3 = EncoderBlock(base_ch*4, base_ch*8) # 1/8
        self.enc4 = EncoderBlock(base_ch*8, base_ch*8) # 1/16

        # decoder
        self.dec3 = DecoderBlock(in_ch=base_ch*8, skip_ch=base_ch*8, out_ch=base_ch*8)
        self.dec2 = DecoderBlock(in_ch=base_ch*8, skip_ch=base_ch*4, out_ch=base_ch*4)
        self.dec1 = DecoderBlock(in_ch=base_ch*4, skip_ch=base_ch*2, out_ch=base_ch*2)
        self.dec0 = DecoderBlock(in_ch=base_ch*2, skip_ch=base_ch,   out_ch=base_ch)

        # head
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, x):
        # stem
        s1 = self.stem1(x)
        s1 = self.stem2(s1)

        # encoder with features for skips
        e1 = self.enc1(s1)   # -> 1/2
        e2 = self.enc2(e1)   # -> 1/4
        e3 = self.enc3(e2)   # -> 1/8
        e4 = self.enc4(e3)   # -> 1/16 (bottleneck)

        # decoder with skips
        d3 = self.dec3(e4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        d0 = self.dec0(d1, s1)

        logits = self.head(d0)
        return logits
