"""
UNet naive and simple implementation.

No intro is needed, citation: https://doi.org/10.48550/arXiv.1505.04597

* Brief
    Enconder-decoder architecture and heavy use of data augmentation. Contracting path
    captures context and the symmetric expanding path facillitates location in the
    actual reconstructed image of the features extracted along the deeper levels.
* Main components:
    - conv 3x3 + ReLU
    - copy and crop (concatenation actually)
    - max pool 2x2 with stride 2 for downsampling
    - up-conv 2x2
    - conv 1x1
* Pytorch concepts:
    - nn trainable parameters (model layers) must be initialized in __init__ just once
    not in forward or any other method, for the whole class to keep track of its params.
    - nn.Sequential: given the previous constrain, sequential allows to easiliy chain
    modules in a pipeline that automatically create these consecutive layers and passes
    input to first module, propagating then the output throughout the pipeline.
    - nn.ModuleList: this one differs from the previous, as its name indicates, in the 
    sense that this is just a list of modules, NOT connected in a cascading way.
* UNet in Pytorch
    - to be train:
        1. four contracting blocks
        2. one bottleneck block -> bridge between paths
        3. four expanding blocks
        * actually four is just a number, of course we can change it (#features)
"""
import sys
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F


logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, padding=0):
        super().__init__()
        self.conv = nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, 3, padding=padding),
                        nn.ReLU(),
                        nn.Conv2d(out_channels, out_channels, 3, padding=padding),
                        nn.ReLU(),
                    )
    def forward(self, x):
        return self.conv(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, padding=0):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels, padding=padding)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv(x)        

        return self.pool(x), x


class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, padding=0):
        super().__init__()
        # ConvTranspose2d introduces checkerboard artifact.
        # self.upconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.padding = padding

        self.upconv = nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(in_channels, out_channels, 1)
                )
        self.conv = DoubleConv(2 * out_channels, out_channels, padding=padding)
    
    def _concat(self, skip, x):
        """
        skip is larger than x by construction. Following original paper, no padding to avoid
        cropping.
        """
        *_, rows1, cols1 = skip.shape
        *_, rows2, cols2 = x.shape

        skip_prime = skip[
                ...,
                rows1 // 2 - rows2 // 2: rows1 // 2 + rows2 // 2,
                cols1 // 2 - cols2 // 2: cols1 // 2 + cols2 // 2,
            ]
        return torch.cat((skip_prime, x), dim=1)


    def forward(self, x, x_skipped):
        x = self.upconv(x)
        if not self.padding == 1:
            x = self._concat(x_skipped, x)
        else:
             x= torch.cat((x_skipped, x), dim=1)
        x = self.conv(x)        

        return x


class UNet(nn.Module):
    def __init__(
            self,
            features=None,
            input_classes_num=1,
            output_classes_num=1,
            padding=0,
        ):
        super().__init__()
        self.features = features or [64, 128, 256, 512]
        self.input_classes_num = input_classes_num
        self.output_classes_num = output_classes_num

        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()

        in_channels = input_classes_num

        # Down Path
        for feature in self.features:
            self.downs.append(DownBlock(in_channels, feature, padding=padding))
            in_channels = feature

        # Bottleneck
        self.bottleneck = DoubleConv(in_channels, 2 * in_channels, padding=padding)

        # Up Path
        in_channels = 2 * self.features[-1]
        for feature in reversed(self.features):
            self.ups.append(UpBlock(in_channels, feature, padding=padding))
            in_channels = feature

        self.output_conv = nn.Conv2d(self.features[0], output_classes_num, kernel_size=1)

    def forward(self, x):
        skips = []

        for down_block in self.downs:
            x, x_skipped = down_block(x)  
            skips.append(x_skipped)
            
        x = self.bottleneck(x)

        for up_block, skip_connection in zip(self.ups, reversed(skips)):
            x = up_block(x, skip_connection)  
            
        return self.output_conv(x)
            


if __name__ == "__main__":
    # x = torch.rand((1, 1, 572, 572)) # enforce 2^n dims if using padding 1
    x = torch.rand((1, 1, 512, 512))
    print(f"input x: {x.shape}")
    model = UNet(padding=1)
    print()
    print(model)
    print()
    out = model(x)
    print(f"output x: {out.shape}")

    p_count = 0
    p_requires_grad_count = 0
    for name, p in model.named_parameters():
        print(name, p.mean().item(), p.std().item())
        p_count += p.numel()
        if p.requires_grad:
            p_requires_grad_count += p.numel()
    print(f"Total parameters: {p_count}")
    print(f"Total trainable parameters: {p_requires_grad_count}")

    print("Estimated memory size for float32 weights")
    print(f"\t{p_count * sys.getsizeof(torch.tensor([1.]).item()) / (1024 * 1024):.3f} MB")



