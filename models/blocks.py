from __future__ import annotations

import torch
import torch.nn as nn


class ConvNormAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + ReLU block (cleanly fuseable for NPU/ONNX)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] | None = None,
        dilation: int | tuple[int, int] = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        if padding is None:
            kh, kw = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
            dh, dw = dilation if isinstance(dilation, tuple) else (dilation, dilation)
            padding = (((kh - 1) * dh) // 2, ((kw - 1) * dw) // 2)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResBlock(nn.Module):
    """Pure 2D standard Conv+BN+ReLU residual block with optional asymmetric stride."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int | tuple[int, int] = 1,
    ) -> None:
        super().__init__()
        self.conv1 = ConvNormAct(in_channels, out_channels, kernel_size=3, stride=stride)
        self.conv2 = ConvNormAct(out_channels, out_channels, kernel_size=3, stride=1, act=False)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = ConvNormAct(
                in_channels, out_channels, kernel_size=1, stride=stride, padding=0, act=False
            )
        else:
            self.shortcut = nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.shortcut(x))


class ContextResBlock(nn.Module):
    """Multi-scale 2D context block (3x3 + dilated 3x3 + 1x7 strip) using standard NPU Conv ops."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        b1 = channels // 2
        b2 = channels // 4
        b3 = channels - b1 - b2
        self.branch_local = ConvNormAct(channels, b1, kernel_size=3, stride=1)
        self.branch_dilated = ConvNormAct(channels, b2, kernel_size=3, stride=1, dilation=2)
        self.branch_strip = ConvNormAct(channels, b3, kernel_size=(1, 7), stride=1)
        self.proj = ConvNormAct(channels, channels, kernel_size=1, stride=1, padding=0, act=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        merged = torch.cat(
            [self.branch_local(x), self.branch_dilated(x), self.branch_strip(x)],
            dim=1,
        )
        return self.act(x + self.proj(merged))


class SlotContextBlock(nn.Module):
    """Residual inter-slot context over K character slots via fuseable 2D (1x3) convolutions."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = ConvNormAct(channels, channels, kernel_size=(1, 3), stride=1, padding=(0, 1))
        self.conv2 = ConvNormAct(
            channels, channels, kernel_size=(1, 3), stride=1, padding=(0, 1), act=False
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, K, D) -> (N, D, 1, K)
        h = x.transpose(1, 2).unsqueeze(2)
        y = self.act(h + self.conv2(self.conv1(h)))
        return y.squeeze(2).transpose(1, 2)
