# Native Mamba-1 CUDA build

The project uses the CUDA implementation behind
`mamba_ssm.ops.selective_scan_interface.selective_scan_fn`. It does not use a
Python reference scan as a runtime fallback. A failed native import or a
non-CUDA invocation must fail explicitly.

## Reproducible environment

Run these commands from the repository root.

```bash
conda env create --file environment.yml
conda activate PhySem-CenterMamba
bash scripts/build_native_mamba.sh
```

The build is pinned to:

- Python 3.12;
- PyTorch 2.11.0 + CUDA 12.8;
- NVIDIA `cuda-nvcc` 12.8.93;
- Conda GCC/G++ 11.2;
- `mamba-ssm` 2.3.2.post1;
- a single `sm_80` CUDA target to avoid compiling all upstream targets.

The `sm_80` wheel was validated on NVIDIA A40 (Ampere, compute capability 8.6).
For other NVIDIA architectures, build a compatible version of the pinned Mamba kernel.

The NVIDIA Conda layout puts CUDA headers under
`${CONDA_PREFIX}/targets/x86_64-linux/include`, not just
`${CONDA_PREFIX}/include`. The build script therefore sets `CPATH`,
`CPLUS_INCLUDE_PATH`, `LIBRARY_PATH`, and `CUDA_HOME` explicitly and uses the
Conda GCC/G++ binaries. It applies a version-pinned patch that removes
unrelated upstream CUDA targets. A future `mamba-ssm` version requires a new
audited patch rather than a silent fuzzy substitution.

## Verification and recorded artifact

The build script installs the resulting wheel without dependency resolution,
copies it to `outputs/wheels/`, prints its SHA256, and runs:

```bash
python -m scripts.check_native_mamba
```

The project uses the Mamba-1 scan. The pinned `mamba-ssm` distribution also
declares `tilelang`, `quack-kernels` and `apache-tvm-ffi` for its Mamba-3
paths. The build script installs the wheel without these dependencies.
