# Third-party code and data

Nothing below is included in this release. The setup scripts download it from the original source.

## Code

| Project | License | Use here |
|---|---|---|
| [Mask DINO](https://github.com/IDEA-Research/MaskDINO) | Apache-2.0 | Base model. `training/patch_maskdino.py` quotes short lines of it as replacement targets. |
| [Detectron2](https://github.com/facebookresearch/detectron2) | Apache-2.0 | Training framework |
| [Mask2Former](https://github.com/facebookresearch/Mask2Former) | MIT; its Deformable-DETR part is Apache-2.0 | Baseline |
| [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) | AGPL-3.0 | Baseline. `training/yolo_s5mars.py` calls it as an installed package. |
| [pycocotools](https://github.com/ppwwyyxx/cocoapi) | BSD-2-Clause | COCO matching and AP |

`MarsDatasetMapper` in `training/train_mars.py` is adapted from the instance dataset mapper of Mask DINO, which follows
Detectron2 (both Apache-2.0). Change: photometric jitter before the resize and crop.

## Data

| Dataset | Source | Terms stated by the source |
|---|---|---|
| S5Mars | [authors' repository](https://github.com/JHang2020/S5Mars_SSL), [Hugging Face copy](https://huggingface.co/datasets/Voxel51/S5Mars) (source of the split lists of the runs; identical to those in the dataset) | "Research use" on the Hugging Face card; none in the repository |
| AI4MARS | [Zenodo, doi:10.5281/zenodo.15995036](https://zenodo.org/records/15995036) | CC BY 4.0 (version 0.6). The paper used the earlier merged release 0.1. |
| SynMars-TW | [CVIR-Lab/SynMars, branch SynMars-TW](https://github.com/CVIR-Lab/SynMars/tree/SynMars-TW) | No license stated; asks for citation of the dataset papers |
