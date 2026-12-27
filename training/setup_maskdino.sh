#!/usr/bin/env bash
# Mask DINO, Detectron2 and the COCO initialization weights (as run on Kaggle, PyTorch 2.x, CUDA)
set -e

# 1. Reset workspace repositories (preserve cached JSONs, pretrained weights, and training outputs)
cd /kaggle/working
rm -rf detectron2 MaskDINO /tmp/detectron2

# 2. Install Detectron2 and MaskDINO dependencies (fail fast — never mask errors)
pip install fvcore iopath yacs omegaconf cloudpickle pycocotools shapely h5py submitit

# 3. Clone and install Detectron2 in /tmp so build artifacts do not bloat /kaggle/working
git clone https://github.com/facebookresearch/detectron2.git /tmp/detectron2
git -C /tmp/detectron2 checkout -q 8b61e102e7708427e039ecd9691bf159f4d34e5d  # inferred, see VERSIONS.md
cd /tmp/detectron2
FORCE_CUDA=0 python -m pip install --no-build-isolation --no-deps .
rm -rf /tmp/detectron2

# 4. Clone IDEA-Research/MaskDINO and install requirements.txt strictly
cd /kaggle/working
git clone https://github.com/IDEA-Research/MaskDINO.git
git -C MaskDINO checkout -q 3831d8514a3728535ace8d4ecc7d28044c42dd14  # inferred, see VERSIONS.md
cd MaskDINO
pip install -r requirements.txt

# 5. Apply PyTorch 2.x C++ API compatibility patches to MaskDINO MultiScaleDeformableAttention CUDA ops
cd /kaggle/working/MaskDINO/maskdino/modeling/pixel_decoder/ops
rm -rf build/

find src/ -type f \( -name "*.cpp" -o -name "*.cu" -o -name "*.cuh" -o -name "*.h" \) -exec sed -i 's/\.type()\.is_cuda()/.is_cuda()/g' {} +
find src/ -type f \( -name "*.cpp" -o -name "*.cu" -o -name "*.cuh" -o -name "*.h" \) -exec sed -i 's/value\.type()/value.scalar_type()/g' {} +
find src/ -type f \( -name "*.cpp" -o -name "*.cu" -o -name "*.cuh" -o -name "*.h" \) -exec sed -i 's/\.data</.data_ptr</g' {} +
find src/ -type f -name "*.cuh" -exec sed -i 's|#include <THC/THCAtomics.cuh>|#include <ATen/cuda/Atomic.cuh>|g' {} +

# 6. Compile and install MultiScaleDeformableAttention for P100 (6.0), T4 (7.5), and L4 (8.9)
export TORCH_CUDA_ARCH_LIST="6.0;7.5;8.9"
python -m pip install --no-build-isolation --no-deps .

# 7. COCO initialization weights. INIT_HID=2048 (first series): the checkpoint belongs to another upstream config (hidden width
#    2048, four feature levels), so 85 tensors do not fit the model and start from random values; see README.md.
#    INIT_HID=1024 (Base-full): the checkpoint of the config used. run.sh sets the variable from the run config.
case "${INIT_HID:-2048}" in
    2048) CKPT=maskdino_r50_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask46.3ap_box51.7ap.pth ;;
    1024) CKPT=maskdino_r50_50ep_300q_hid1024_3sd1_instance_maskenhanced_mask46.1ap_box51.5ap.pth ;;
    *) echo "INIT_HID must be 1024 or 2048"; exit 1 ;;
esac
mkdir -p /kaggle/working/pretrained_weights
WEIGHTS_PATH="/kaggle/working/pretrained_weights/maskdino_r50_50ep.pth"
if [ ! -f "$WEIGHTS_PATH" ]; then
    wget -q --show-progress -O "$WEIGHTS_PATH" "https://github.com/IDEA-Research/detrex-storage/releases/download/maskdino-v0.1.0/$CKPT"
else
    echo "Pretrained COCO weights ready at $WEIGHTS_PATH (not checked against INIT_HID)"
fi

# 8. Smoke-verify Detectron2 and compiled MSDeformAttn CUDA extension
cd /kaggle/working/MaskDINO
python -c "import detectron2; print('Detectron2 version:', detectron2.__version__)"
python -c "import torch; from maskdino.modeling.pixel_decoder.ops.modules import MSDeformAttn; attn = MSDeformAttn(256, 4, 8, 4); print('MSDeformAttn CUDA extension verified:', attn is not None)"
