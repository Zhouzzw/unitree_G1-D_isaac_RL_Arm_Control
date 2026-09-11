# SPDX-License-Identifier: Apache-2.0
# 在裸 python 里启用 pxr（独立于 Kit 冷启动）—— source 后即可 import pxr。
# 用法: source scripts/usd_env.sh   （完成后 conda env 不切换，直接用 `python ...`）

source ~/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
PX="${CONDA_PREFIX}/lib/python3.11/site-packages"
UD="${PX}/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311"
export PYTHONPATH="${UD}:${PYTHONPATH}"
export LD_LIBRARY_PATH="${UD}/bin:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"
export PXR_PLUGINPATH_NAME="${UD}/bin/usd"