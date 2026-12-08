"""MIT DSFormer topology adapted to common bands-first HSI patches."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class _LayerNorm2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class _TokenSelectiveAttention(nn.Module):
    def __init__(self, dim: int, heads: int, keep_ratio: float, groups: int) -> None:
        super().__init__()
        if dim % groups or (dim // groups) % heads:
            raise ValueError("DSFormer dimension must divide into groups and heads")
        self.heads, self.groups, self.keep_ratio = heads, groups, keep_ratio
        self.temperature = nn.Parameter(torch.ones(1, heads, 1, 1))
        self.qkv = nn.Conv3d(groups, groups * 3, 1, bias=False)
        self.qkv_spatial = nn.Conv3d(
            groups * 3, groups * 3, (1, 3, 3), padding=(0, 1, 1),
            groups=groups * 3, bias=False,
        )
        self.output = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        grouped = x.reshape(batch, self.groups, channels // self.groups, height, width)
        query, key, value = self.qkv_spatial(self.qkv(grouped)).chunk(3, dim=1)
        head_dim = channels // self.groups // self.heads
        def flatten(item: torch.Tensor) -> torch.Tensor:
            return item.reshape(batch, self.groups, self.heads, head_dim, height * width) \
                .permute(0, 2, 3, 4, 1).reshape(batch, self.heads, head_dim, -1)
        query, key, value = map(flatten, (query, key, value))
        query, key = F.normalize(query, dim=-1), F.normalize(key, dim=-1)
        attention = query.transpose(-2, -1) @ key * self.temperature
        count = max(1, int(attention.shape[-1] * self.keep_ratio))
        indices = torch.topk(attention, count, dim=-1).indices
        mask = torch.zeros_like(attention, dtype=torch.bool).scatter_(-1, indices, True)
        attention = attention.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        output = (attention @ value.transpose(-2, -1)).transpose(-2, -1)
        output = output.reshape(batch, self.heads, head_dim, height * width, self.groups) \
            .permute(0, 4, 1, 2, 3).reshape(batch, channels, height, width)
        return self.output(output)


class _TSFABlock(nn.Module):
    def __init__(self, dim: int, heads: int, kernel: int, ratio: float, groups: int) -> None:
        super().__init__()
        self.norm1, self.norm2 = _LayerNorm2d(dim), _LayerNorm2d(dim)
        self.attention = _TokenSelectiveAttention(dim, heads, ratio, groups)
        self.project_in = nn.Conv2d(dim, 180, 1, bias=False)
        self.depthwise = nn.Conv2d(180, 180, kernel, padding=kernel // 2, groups=180, bias=False)
        self.project_out = nn.Conv2d(180, dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        return x + self.project_out(F.relu(self.depthwise(self.project_in(self.norm2(x)))))


class _LargeKernelGate(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        half = dim // 2
        self.dw3 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.dw5 = nn.Conv2d(dim, dim, 5, padding=4, dilation=2, groups=dim)
        self.branch1, self.branch2 = nn.Conv2d(dim, half, 1), nn.Conv2d(dim, half, 1)
        self.spatial = nn.Conv2d(2, 2, 1)
        hidden = max(dim // 16, 32)
        self.channel1 = nn.Sequential(nn.Conv2d(dim, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU())
        self.channel2 = nn.Conv2d(hidden, dim, 1, bias=False)
        self.out = nn.Conv2d(half, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.branch1(self.dw3(x)), self.branch2(self.dw5(self.dw3(x)))
        joined = torch.cat((a, b), dim=1)
        spatial = self.spatial(torch.cat((joined.mean(1, keepdim=True), joined.amax(1, keepdim=True)), 1)).sigmoid()
        channel = self.channel2(self.channel1(joined.mean(dim=(-2, -1), keepdim=True)))
        channel = channel.reshape(x.shape[0], 2, x.shape[1] // 2, 1, 1).softmax(1)
        gate = a * channel[:, 0] * spatial[:, :1] + b * channel[:, 1] * spatial[:, 1:]
        return x * self.out(gate).sigmoid()


class _KSFABlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.BatchNorm2d(dim), nn.BatchNorm2d(dim)
        self.pre, self.post = nn.Conv2d(dim, dim, 1), nn.Conv2d(dim, dim, 1)
        self.gate = _LargeKernelGate(dim)
        self.mlp1 = nn.Conv2d(dim, dim, 1)
        self.mlp_dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.mlp2 = nn.Conv2d(dim, dim, 1)
        self.scale1 = nn.Parameter(torch.full((dim, 1, 1), 1e-2))
        self.scale2 = nn.Parameter(torch.full((dim, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm1(x)
        z = self.post(self.gate(F.gelu(self.pre(z)))) + z
        x = x + self.scale1 * z
        z = self.mlp2(F.gelu(self.mlp_dw(self.mlp1(self.norm2(x)))))
        return x + self.scale2 * z


class DSFormerBaseline(nn.Module):
    """Official TSFA/KSFA DSFormer after externally audited 30-D PCA."""

    def __init__(self, *, input_bands: int, num_classes: int, patch_size: int,
                 embed_dim: int = 128, internal_patch: int = 2, depth: int = 6,
                 heads: int = 8, kernel_size: int = 3, keep_ratio: float = 0.4,
                 group_num: int = 4) -> None:
        super().__init__()
        if input_bands != 30:
            raise ValueError("Official DSFormer requires exactly 30 PCA channels")
        self.input_bands, self.patch_size = input_bands, patch_size
        self.stem = nn.Conv2d(30, embed_dim, 3, padding=1)
        self.patch_embed = nn.Conv2d(embed_dim, embed_dim, internal_patch, stride=internal_patch)
        self.patch_norm = nn.LayerNorm(embed_dim)
        self.tsfa = nn.ModuleList(_TSFABlock(embed_dim, heads, kernel_size, keep_ratio, group_num) for _ in range(depth))
        self.ksfa = _KSFABlock(embed_dim)
        self.head_norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward_features(self, patches: torch.Tensor) -> torch.Tensor:
        """Return the audited pre-classifier representation.

        Keeping this extraction inside the baseline guarantees that the
        integrated robustness expert and the standalone comparison use the
        identical TSFA/KSFA path.
        """
        if patches.ndim != 4 or patches.shape[1:] != (30, self.patch_size, self.patch_size):
            raise ValueError("DSFormer patch shape does not match configuration")
        x = self.patch_embed(self.stem(patches))
        x = self.patch_norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        for index, layer in enumerate(self.tsfa):
            if index in (0, 3):
                x = self.ksfa(x)
            x = layer(x)
        return self.head_norm(x.mean(dim=(-2, -1)))

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(patches))
