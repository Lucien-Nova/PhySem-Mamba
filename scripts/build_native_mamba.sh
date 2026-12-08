#!/usr/bin/env bash
set -euo pipefail

readonly EXPECTED_ENV_NAME="PhySem-CenterMamba"
readonly MAMBA_VERSION="2.3.2.post1"
readonly PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
readonly PATCH_FILE="${PROJECT_ROOT}/scripts/patches/mamba_ssm_2.3.2_post1_sm80.patch"
readonly WHEEL_OUTPUT="${PROJECT_ROOT}/outputs/wheels"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "ERROR: activate the ${EXPECTED_ENV_NAME} Conda environment first." >&2
  exit 2
fi
if [[ "$(basename -- "${CONDA_PREFIX}")" != "${EXPECTED_ENV_NAME}" ]]; then
  echo "ERROR: expected Conda environment ${EXPECTED_ENV_NAME}, got ${CONDA_PREFIX}." >&2
  exit 2
fi
if [[ ! -x "${CONDA_PREFIX}/bin/python" || ! -x "${CONDA_PREFIX}/bin/nvcc" ]]; then
  echo "ERROR: the active Conda environment is missing Python or nvcc." >&2
  exit 2
fi
if [[ ! -f "${PATCH_FILE}" ]]; then
  echo "ERROR: missing architecture patch ${PATCH_FILE}." >&2
  exit 2
fi

build_root="$(mktemp -d /tmp/physem-native-mamba.XXXXXX)"
cleanup() {
  case "${build_root}" in
    /tmp/physem-native-mamba.*) rm -rf -- "${build_root}" ;;
    *) echo "WARNING: refusing to remove unexpected path ${build_root}." >&2 ;;
  esac
}
trap cleanup EXIT

mkdir -p "${build_root}/wheelhouse" "${WHEEL_OUTPUT}"
"${CONDA_PREFIX}/bin/python" -m pip download \
  --no-deps \
  --no-binary=mamba-ssm \
  --dest "${build_root}" \
  "mamba-ssm==${MAMBA_VERSION}"

sdist_path="$(find "${build_root}" -maxdepth 1 -type f -name 'mamba_ssm-*.tar.gz' -print -quit)"
if [[ -z "${sdist_path}" ]]; then
  echo "ERROR: pip did not download the expected mamba-ssm source archive." >&2
  exit 3
fi
tar -xzf "${sdist_path}" -C "${build_root}"
source_dir="${build_root}/mamba_ssm-${MAMBA_VERSION}"
patch --directory="${source_dir}" --strip=1 < "${PATCH_FILE}"

export CUDA_HOME="${CONDA_PREFIX}"
export CC="${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-gcc"
export CXX="${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-g++"
export CPATH="${CONDA_PREFIX}/targets/x86_64-linux/include${CPATH:+:${CPATH}}"
export CPLUS_INCLUDE_PATH="${CONDA_PREFIX}/targets/x86_64-linux/include${CPLUS_INCLUDE_PATH:+:${CPLUS_INCLUDE_PATH}}"
export LIBRARY_PATH="${CONDA_PREFIX}/targets/x86_64-linux/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}"
export MAMBA_FORCE_BUILD="TRUE"
export MAX_JOBS="${MAX_JOBS:-4}"

"${CONDA_PREFIX}/bin/python" -m pip wheel \
  --no-build-isolation \
  --no-deps \
  --wheel-dir "${build_root}/wheelhouse" \
  "${source_dir}"

wheel_path="$(find "${build_root}/wheelhouse" -maxdepth 1 -type f -name 'mamba_ssm-*.whl' -print -quit)"
if [[ -z "${wheel_path}" ]]; then
  echo "ERROR: the mamba-ssm wheel build did not produce a wheel." >&2
  exit 3
fi
cp -- "${wheel_path}" "${WHEEL_OUTPUT}/"
"${CONDA_PREFIX}/bin/python" -m pip install --no-deps --force-reinstall "${wheel_path}"
sha256sum "${WHEEL_OUTPUT}/$(basename -- "${wheel_path}")"
"${CONDA_PREFIX}/bin/python" "${PROJECT_ROOT}/scripts/check_native_mamba.py"
