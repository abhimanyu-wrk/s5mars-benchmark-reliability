# Software versions of the runs

## Found in the logs

The Mask DINO and Mask2Former logs contain the Detectron2 environment report. All of these reports give the same versions:

| Component | Version |
|---|---|
| Python | 3.13.15 |
| PyTorch, torchvision | 2.11.0+cu128, 0.26.0+cu128 |
| CUDA (compiler), cuDNN | 12.8, 9.19 |
| NVIDIA driver, GPU | 580.178.04, 2 x Tesla T4 |
| Detectron2 | 0.6, built from source |
| MultiScaleDeformableAttention | 1.0, built from source |
| NumPy, SciPy, OpenCV (`cv2`), Pillow | 2.1.3, 1.16.3, 4.14.0, 12.3.0 |
| pycocotools, timm | 2.0.11, 1.0.29 |
| fvcore, iopath | 0.1.5.post20221221, 0.1.10 |
| Ultralytics (YOLO11m-seg) | 8.3.253, with the same Python and PyTorch |

`requirements-training.txt` lists them for `pip`. The versions of minor dependencies come from the installation messages of
one log.

## Inferred: source commits

The runs of the first series cloned the main branches without fixing a commit, and the logs do not print one. The twelve Mask DINO and
Mask2Former runs started on 26 and 27 December 2026 checked out the commits in the table (Detectron2: the last one) and logged them.
For the others: We inferred the commits from the
start time of each session (`sessions.csv`) and the public history of the repositories. `setup_maskdino.sh` and
`setup_m2f.sh` check out these commits. The original runs did not have this step.

| Repository | Commit | Basis |
|---|---|---|
| Mask DINO | `3831d8514a3728535ace8d4ecc7d28044c42dd14` | newest commit since December 2023, so the same for all runs |
| Mask2Former | `9b0651c6c1d5b3af2e6da0589b719c514ec0d69a` | newest commit since May 2022, so the same for all runs |
| Detectron2 | `247691a1c292654867deb35cabb27f18d75a1363` | sessions before 8 December 2026, 16:35 UTC |
| Detectron2 | `120de07ce38535a4ad7de8b0d88112a6d4f693c5` | sessions from then until 18 December 2026, 05:52 UTC |
| Detectron2 | `8b61e102e7708427e039ecd9691bf159f4d34e5d` | later sessions; used by the setup scripts |

The three Detectron2 commits differ only in comments for a type checker in `projects/DensePose`, which is not used here.

## Unknown

- The commits of the first series were not recorded at run time, as explained.
- Checksums of the downloaded COCO weights were not recorded. The file names are in the configs.
- The start times of the YOLO11m-seg runs are not in `sessions.csv`, because their logs have no Detectron2 report.
- The setup scripts with fixed commits, and `run.sh` as a whole, were checked for syntax only.
