# PhySem-Mamba

PhySem-Mamba is a hyperspectral image classifier that combines a CenterMamba
and DSFormer visual path with wavelength-aware tokenization (WAT),
attribute-grounded selective scanning (AGSS), and pairwise semantic
boundary routing (PSB-MSBA).

The source package is `physem/`. The training, preprocessing and
evaluation entry points are in `scripts/`. The paper's dataset and
model settings are in `configs/`. The Toulouse priors and frozen text
embeddings are in `knowledge/reviewed/`.

## Installation

Run commands from the repository root. Training uses PyTorch and the
native Mamba-1 selective scan on NVIDIA CUDA. The supplied build targets
Ampere and was validated on NVIDIA A40.

```bash
conda env create --file environment.yml
conda activate PhySem-CenterMamba
python -m pip install -e '.[gis]'
bash scripts/build_native_mamba.sh
python -m pytest -q
```

[Native kernel build details](docs/native_mamba_build.md).

## Datasets

Download the original files from their providers under the applicable dataset
terms. Arrange them relative to the repository root as follows.

| Dataset | Local path | Required files |
| --- | --- | --- |
| Indian Pines | `data/raw/indian_pines/` | `Indian_pines_corrected.mat`, `Indian_pines_gt.mat` |
| Pavia University | `data/raw/pavia_university/` | `PaviaU.mat`, `PaviaU_gt.mat` |
| Salinas | `data/raw/salinas/` | `Salinas_corrected.mat`, `Salinas_gt.mat` |
| WHU-Hi-HongHu | `data/raw/whu_hi/WHU-Hi-HongHu/` | `WHU-Hi-HongHu.bsq/.hdr`, `WHU-Hi-HongHu_gt.bsq/.hdr` |
| Toulouse | `data/raw/toulouse/TlseHypDataSet/` | Nine rectified reflectance ENVI pairs and the official `ground_truth/`, `default_splits/`, and `metadata/` directories |

Toulouse uses tiles `1b`, `1c`, `1d`, `1e`, `3a`, `3d`, `3e`, `5c`,
and `9c`. Use the pinned support files at revision
`6fb50c53dc06e0a81dabb77f47cf69844bddf4d1`. Preprocessing verifies the
split files against the pinned SHA-256 hashes. [Toulouse dataset](https://www.toulouse-hyperspectral-data-set.com/) ·
[Support files](https://huggingface.co/datasets/Romain3Ch216/TlseHypDataSet/tree/6fb50c53dc06e0a81dabb77f47cf69844bddf4d1) ·
[Checksums](data/metadata/toulouse_official_support_sha256.txt).

[Indian Pines, Pavia University and Salinas](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) ·
[WHU-Hi](https://rsidea.whu.edu.cn/resource_WHUHi_sharing.htm).

## Toulouse Full

Preprocessing generates patch-footprint-buffered splits, training-only
normalization, band projections and boundary labels. The first two commands
prepare the labeled index and the K-shot artifacts. Build the spatial cache
once for all splits. The following commands use split 1 with 10 shots per class.

```bash
python -m scripts.prepare_toulouse --patch-size 7
python -m scripts.prepare_toulouse_t1 --patch-size 7
python -m scripts.build_toulouse_spatial_cache
python -m scripts.build_toulouse_boundary_index
python -m scripts.prepare_toulouse_visual_pca --split-index 1 --components 64 \
  --output data/processed/toulouse/train_center_pca/patch07/split01_10shot_pca64.npz
python -m scripts.train_toulouse_stage9 --config configs/experiments/toulouse_full.yaml
```

The eight-split experiments use split indices 1–8 and model seeds
48001–48003. Prepare the training-center PCA for the selected split and pass
its path with `--visual-pca-artifact`. Pass distinct `--output-directory`,
`--log`, and `--report` paths for each run. The supplied default config
uses the three-stage schedule. The matched 600-step comparison uses the
separate configuration described below.

## Toulouse matched phase-II comparison

The 600-step comparison uses split 3 or 4 and model seed 49808. Start from
the publication settings in `configs/experiments/toulouse_matched_phase2.yaml`.
Both models retain WAT and the spectral branch in phase II. The comparator
disables AGSS, semantic logit fusion and PSB-MSBA; the phase-II validation
forward also bypasses routing for Full.

For split 3, prepare its PCA with the preprocessing command above, substituting
`--split-index 3` and the output filename `split03_10shot_pca64.npz`.

```bash
config=configs/experiments/toulouse_matched_phase2.yaml
python -m scripts.train_toulouse_stage9 --config "$config" --ablation-variant a7
python -m scripts.train_toulouse_stage9 --config "$config" --ablation-variant a0 \
  --output-directory outputs/toulouse_matched_comparator/checkpoints \
  --log outputs/toulouse_matched_comparator/training_log.jsonl \
  --report outputs/toulouse_matched_comparator/training_report.json
```

For split 4, regenerate its PCA and use `--split-index 4` and
`--visual-pca-artifact` with that split's path. Set distinct output paths for
each split. The release recipe uses the settings reported in the paper and
archived metadata, with repository-relative output locations.
The frozen-checkpoint controls and matched band deletion have separate
validation scripts, `scripts.evaluate_toulouse_checkpoint_controls` and
`scripts.evaluate_toulouse_band_deletion`. Supply the training YAML and use
`--split-index` and `--visual-pca-artifact` to repeat any split or PCA overrides.

## No-Physical training

For random-pixel evaluation (P1), the dataset-specific configuration fixes
the split at seed 48001. The model seeds are 48001–48005 and the training
budget is 200 epochs. The following commands use Pavia University.

```bash
python -m scripts.prepare_centermamba_paper_protocol \
  --config configs/experiments/centermamba_paper_pavia_university.yaml
python -m scripts.train_p1 --dataset pavia_university --model-seed 48001 \
  --report outputs/p1/pavia_seed48001.json \
  --checkpoint outputs/p1/pavia_seed48001.pt
```

For spatially disjoint validation (P4), use a 9-pixel patch for Pavia
University and Salinas, or a 15-pixel patch for HongHu. The paper uses five
splits, 10 shots per class, and model seeds 48001–48003 for these datasets.

```bash
python -m scripts.generate_spatial_splits --dataset pavia_university --patch-size 9
python -m scripts.train_p4 --dataset pavia_university --split-index 1 \
  --model-seed 48001 --shots-per-class 10 \
  --report outputs/p4/pavia_split01_seed48001.json \
  --checkpoint outputs/p4/pavia_split01_seed48001.pt
```

The HongHu family-compatible boundary study has a separate trainer.
Generate the HongHu P4 splits with `--patch-size 15` and select one of the
family supervision variants with `--variant`.

```bash
python -m scripts.train_honghu_t14_family_boundary --variant bg \
  --split-index 1 --model-seed 48001
```

## Attribution

The DSFormer expert uses the architecture adapted from the MIT-licensed
upstream implementation at revision `19d48315c79b3e1cf20672743922fdc6dc1cf63a`.
[DSFormer](https://github.com/YichuXu/DSFormer) · [MIT notice](licenses/DSFormer-MIT.txt).

The CenterMamba implementation was written from the published architecture.
The reviewed Toulouse knowledge configuration records the frozen
all-mpnet-base-v2 encoder revision. [CenterMamba](https://github.com/zhang2508/CenterMamba) ·
[Text encoder](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) ·
[Knowledge configuration](configs/knowledge/toulouse.yaml).
