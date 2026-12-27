#!/usr/bin/env bash
set -e
# Mask2Former R50 baseline: same Detectron2 build, same MSDeformAttn
# PyTorch-2.x patches and same arch list as in setup_maskdino.sh.
cd /kaggle/working
rm -rf detectron2 Mask2Former /tmp/detectron2

pip install fvcore iopath yacs omegaconf cloudpickle pycocotools shapely h5py submitit

git clone https://github.com/facebookresearch/detectron2.git /tmp/detectron2
git -C /tmp/detectron2 checkout -q 8b61e102e7708427e039ecd9691bf159f4d34e5d  # inferred, see VERSIONS.md
cd /tmp/detectron2
FORCE_CUDA=0 python -m pip install --no-build-isolation --no-deps .
rm -rf /tmp/detectron2

cd /kaggle/working
git clone https://github.com/facebookresearch/Mask2Former.git
git -C Mask2Former checkout -q 9b0651c6c1d5b3af2e6da0589b719c514ec0d69a  # inferred, see VERSIONS.md
cd Mask2Former
pip install -r requirements.txt

cd /kaggle/working/Mask2Former/mask2former/modeling/pixel_decoder/ops
rm -rf build/
find src/ -type f \( -name "*.cpp" -o -name "*.cu" -o -name "*.cuh" -o -name "*.h" \) -exec sed -i 's/\.type()\.is_cuda()/.is_cuda()/g' {} +
find src/ -type f \( -name "*.cpp" -o -name "*.cu" -o -name "*.cuh" -o -name "*.h" \) -exec sed -i 's/value\.type()/value.scalar_type()/g' {} +
find src/ -type f \( -name "*.cpp" -o -name "*.cu" -o -name "*.cuh" -o -name "*.h" \) -exec sed -i 's/\.data</.data_ptr</g' {} +
find src/ -type f -name "*.cuh" -exec sed -i 's|#include <THC/THCAtomics.cuh>|#include <ATen/cuda/Atomic.cuh>|g' {} +
export TORCH_CUDA_ARCH_LIST="6.0;7.5;8.9"
python -m pip install --no-build-isolation --no-deps .

# COCO instance-segmentation R50 initialisation (Mask2Former model zoo)
mkdir -p /kaggle/working/pretrained_weights
W=/kaggle/working/pretrained_weights/mask2former_r50_coco_instance.pkl
PREV_W=$(find /kaggle/input -maxdepth 6 -name "mask2former_r50_coco_instance.pkl" 2>/dev/null | head -n 1 || true)
if [ ! -f "$W" ] && [ -n "$PREV_W" ]; then cp "$PREV_W" "$W"; fi
if [ ! -f "$W" ]; then
    wget -q -O "$W" https://dl.fbaipublicfiles.com/maskformer/mask2former/coco/instance/maskformer2_R50_bs16_50ep/model_final_3c8ec9.pkl
fi
ls -la "$W"

cd /kaggle/working/Mask2Former
python -c "import detectron2; print('Detectron2', detectron2.__version__)"
python -c "import torch; from mask2former.modeling.pixel_decoder.ops.modules import MSDeformAttn; print('MSDeformAttn OK', MSDeformAttn(256, 4, 8, 4) is not None)"
