#!/usr/bin/env python3
"""Fail-fast CUDA forward/backward check for the native Mamba-1 scan kernel."""

from __future__ import annotations

import importlib.metadata
import json

import torch


def main() -> None:
    """Run a small native selective-scan operation and print an audit record."""
    if not torch.cuda.is_available():
        raise RuntimeError("Native Mamba validation requires a CUDA device")
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "mamba-ssm native selective_scan_cuda could not be imported"
        ) from error

    device = torch.device("cuda")
    batch, channels, length, state = 2, 16, 11, 8
    generator = torch.Generator(device=device).manual_seed(23001)
    u = torch.randn(
        batch, channels, length, device=device, generator=generator, requires_grad=True
    )
    delta = torch.rand(
        batch, channels, length, device=device, generator=generator, requires_grad=True
    )
    a = -torch.rand(channels, state, device=device, generator=generator)
    b = torch.randn(batch, state, length, device=device, generator=generator)
    c = torch.randn(batch, state, length, device=device, generator=generator)
    d = torch.ones(channels, device=device)
    output = selective_scan_fn(u, delta, a, b, c, d)
    output.square().mean().backward()
    if not torch.isfinite(output).all():
        raise RuntimeError("Native selective scan produced a non-finite output")
    if u.grad is None or delta.grad is None:
        raise RuntimeError("Native selective scan did not produce required gradients")
    if not torch.isfinite(u.grad).all() or not torch.isfinite(delta.grad).all():
        raise RuntimeError("Native selective scan produced a non-finite gradient")

    properties = torch.cuda.get_device_properties(device)
    report = {
        "status": "passed",
        "mamba_ssm_version": importlib.metadata.version("mamba-ssm"),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "device_name": properties.name,
        "device_compute_capability": [properties.major, properties.minor],
        "output_shape": list(output.shape),
        "output_finite": True,
        "input_gradient_finite": True,
        "delta_gradient_finite": True,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
