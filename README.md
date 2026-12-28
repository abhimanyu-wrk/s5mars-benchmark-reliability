# Code and data for "Reliability of instance segmentation comparisons on Curiosity rover images: shared scenes, rare classes, and training variability in the S5Mars benchmark"

The paper uses 82 training runs of Mask DINO, Mask2Former and YOLO11m-seg on S5Mars to ask when a difference in COCO AP can
be trusted. This package holds the evaluation tools, the results of every reported run, corrected split files, and the
training code.

| Folder | Content |
|---|---|
| `results/` | One CSV row per run with all measures, bootstrap resamples, and scripts that rebuild the result tables and data figures |
| `splits/` | Corrected S5Mars split files and a script that checks splits for overlap |
| `survey/` | Search log and screening decisions of the literature survey |
| `audit/` | Scripts of the data audit: shared scenes and label agreement (need the images) |
| `relieval/` | Python package and command line tool for any COCO-format benchmark: per-class, rare-class and instance-weighted AP, void-aware AP, threshold-free maps, bootstrap, tests, calibration, split overlap |
| `training/` | Modules, training and evaluation scripts, one config per run, software versions |

Not included: images, label maps, COCO annotation files, saved detections and checkpoints.

## Names

Tables, run ids and configs use the names of the paper. The training code keeps its original class and option names, because
the parameter names in checkpoints depend on them. The columns `cell` and `legacy_id` keep the codes used during the project.

| Paper | In `run_id` | `cell` | In the training code |
|---|---|---|---|
| Base (Mask DINO) | `Base` | VD | no module, default weights |
| Base-full, Base with matching pretrained weights | `Base-full` | VM | `init_hid: 1024` |
| Base+W, loss weighting | `Base+W` | VP | `static_prior`, class `StaticPriorWeighter` |
| Base+M, refinement modules | `Base+M` | SD | `ptpe` + `pgcp` + `ggce` |
| Base+MW | `Base+MW` | SP | `ptpe` + `pgcp` + `ggce` + `static_prior` |
| Base+MW′, learned weighting | `Base+MW-prime` (`configuration`: `Base+MW'`) | SB | `ptpe` + `pgcp` + `ggce` + `amws`, class `AMWS` |
| Texture module | `Base+texture` | PTPE | class `PTPE` |
| Context module | `Base+texture+context` | PTPE-PGCP | class `PGCP` |
| Query memory | `Base+W+query-memory` | GGCE-P | class `GGCE` |
| Context module without FFN | `Base+MW-noFFN` | SP-noFFN | `pgcp_ffn: false` |
| Identity initialization | `Base+MW-identity` | ZI-P | `zero_init: true` |
| One group of losses scaled | `Base-cls1.25`, `Base-box1.25`, `Base-mask0.85` | P-cls, P-box, P-mask | `w_ce`, `w_box`, `w_seg` |
| Other weights | `Base-w1.40-0.70`, `Base-w0.85-1.25` | W140-070, W085-125 | `w_det`, `w_seg` |
| Grayscale images | `Base+W-gray` | VP-gray | `gray: true` |
| Mask2Former, with loss weighting | `Mask2Former`, `Mask2Former+W` | M2F, M2F-P | `arch: mask2former` |
| YOLO11m-seg (input 576) | `YOLO11m-seg-576` | YOLO | `yolo_s5mars.py` |
| YOLO11m-seg, input 512 (control) | `YOLO11m-seg` | YOLO512 | `yolo_s5mars.py` |
| Overlap experiment (YOLO11m-seg at input 512) | `ov_<model>_<list>_s<seed>` | M2F, YOLO512 | `train_list: clean`, `seen1`, `seen2`, `even1` or `even2` |

## Reproduce the tables and figures (no GPU, a few minutes)

```bash
pip install -r requirements.txt
python results/reproduce_tables.py --check
for f in pairings power variance holes_matrix valtest threshold overlap; do python results/figures/fig_$f.py; done
```

The check rebuilds every row of twelve tables from the CSV files and compares it, digit by digit, with the LaTeX tables in
`results/reference/`. It also recomputes 21 statistics quoted in the text. Numbers of the paper that need detections, images or
training logs are listed with their intervals in `results/other_values.csv`; the scripts here do not recompute them.

| Table in the paper | Reference file | Source |
|---|---|---|
| Results on S5Mars | `tab_main.tex` | `s5mars_runs.csv` |
| Further measures on S5Mars | `tab_main_more.tex` | `s5mars_runs.csv` |
| Differences between configurations | `tab_contrasts.tex` | `s5mars_runs.csv` |
| Differences for further measures | `tab_contrasts_more.tex` | `s5mars_runs.csv` |
| Factorial analysis | `tab_factorial.tex` | `s5mars_runs.csv` |
| Variation between training seeds | `tab_noise.tex` | `s5mars_runs.csv` |
| IoU per class of the terrain maps | `tab_iou.tex` | `s5mars_runs.csv` |
| Mask AP per class | `tab_perclass.tex` | `s5mars_runs.csv`, `s5mars_test_class_counts.csv` |
| Model size and speed | `tab_cost.tex` | `complexity.csv` |
| Controls (single runs) | `tab_controls.tex` | `s5mars_runs.csv` |
| Transfer to AI4MARS | `tab_transfer.tex` | `s5mars_runs.csv`, columns `xs_ai4_*` |
| SynMars-TW (only in this package, not in the paper) | `tab_synmars.tex` | `synmars_runs.csv` |
| Effect of training images from the sols of the test images | `tab_overlap.tex` | `s5mars_overlap_runs.csv`; made and compared by `figures/fig_overlap.py` |
| Control for the number of sols | `tab_even.tex` | `s5mars_overlap_runs.csv`; made and compared by `tab_even.py` |
| Overlap experiment, main table | `tab_effect.tex` | the values of `tab_overlap.tex` and `tab_even.tex`, the row for soil, sand, bedrock, and rock from `s5mars_overlap_runs.csv` (mean of the four classes), and rows without Rocknest from `other_values.csv`; not part of a check |
| Share of each class in the seed variance | `tab_shares.tex` | `other_values.csv` and `figures/data/variance_shares.csv`; not part of a check |
| Overlap experiment, terrain maps of Mask2Former | `tab_miou.tex` | `s5mars_overlap_iou.csv`; not part of a check |
| Sensitivity of the contrasts | `tab_sensitivity.tex` | `s5mars_sensitivity_*.csv`; made by `tab_sensitivity.py`, not part of `--check` |
| Published and corrected S5Mars lists | none | `splits/`; not part of this check |
| Agreement of two labels of the same ground | none | needs the images: `audit/label_agreement.py`; values in `other_values.csv` |
| Survey of reporting practice | none | `survey/` |

All tables use every available seed: five per configuration in the main tables, except three for Base+MW′. In the overlap
experiment YOLO11m-seg has five seeds and Mask2Former two.

| Figure in the paper | Made by |
|---|---|
| Differences that single-seed studies would report | `results/figures/fig_pairings.py`, from the run table |
| Seeds and detectable difference | `fig_power.py`, from the run table |
| Influence of each class | `fig_variance.py`, from the run table and stored intervals in `figures/data/` |
| Best IoU of each *hole* instance | `fig_holes_matrix.py`, from `figures/data/hole_instances.csv`, which was computed from the saved detections |
| Change of AP by class with images from the sols of the test images | `fig_overlap.py`, from `s5mars_overlap_runs.csv` and stored intervals |
| Validation and test AP | `fig_valtest.py`, from the run table |
| Mean IoU and score threshold | `fig_threshold.py`, from the run table |
| Example images, *hole* instances, repeated labels, terrain maps | not included: they need the images, and the terrain maps also need the checkpoints |
| Model diagram | not included (drawing) |

Most of these tables and some of the figures are in the supplement of the paper.

## Recompute measures from detections

This needs the dataset and a trained model. `training/prep_s5mars.py` writes the COCO ground truth and
`training/eval_mars.py` the detections. The commands are in `relieval/README.md`.

## Retrain

`training/README.md` describes the configs, the steps and the known limits. One Mask DINO run on S5Mars takes about 10 to 13
hours on two Tesla T4 GPUs. `training/run.sh` was tested from start to end with
shortened runs, one per model family; see `training/README.md`.

## Versions

- **Tables, figures and `relieval`:** tested with Python 3.15.2 and the versions in `requirements-tested.txt`.
- **Training:** `training/VERSIONS.md` lists the versions found in the logs, the source commits (inferred from dates, because
  the logs do not print them), and what is unknown.

## License and citation

Apache-2.0 (`LICENSE`). Third-party code and datasets keep their own terms; see
`THIRD_PARTY.md`. To cite this work, see `CITATION.cff`.
