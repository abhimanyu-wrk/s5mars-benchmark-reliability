# Per-run results

| File | Content |
|---|---|
| `s5mars_runs.csv` | 53 runs trained with the published S5Mars lists: 23 runs of the five Mask DINO configurations of the first series, 5 of Base-full, 5 of Mask2Former, 5 of YOLO11m-seg (input 576), 15 controls |
| `s5mars_overlap_runs.csv` | 29 runs of the overlap experiment, one row per run and set of test images (see below) |
| `s5mars_overlap_val.csv` | Mask AP per class of the 29 runs of the overlap experiment on the 300 validation images, which share no sol with any list (control with unrelated sols) |
| `s5mars_overlap_iou.csv` | IoU per class of the threshold-free terrain maps of the four Mask2Former runs of the overlap experiment, second test half (`h2`), with and without the images from Rocknest (sols 55 to 100) |
| `s5mars_cleanval_runs.csv` | 27 of the first 40 runs scored on the `dedup` validation list; `clean200unlisted` uses only the 200 images that are in no published list. The checkpoints of `Base+MW'` seed 123 and YOLO11m-seg seed 42 were not available |
| `analysis_plan.md` | Plan of the 32 runs started on 26 December 2026, written before any of them had finished, and an addendum of 27 December |
| `other_values.csv` | Numbers quoted in the paper that need detections, images or training logs, with intervals and method; not recomputed by the scripts |
| `ai4mars_runs.csv` | 4 runs trained on AI4MARS: two per round of instance labels (section on how instances are defined) |
| `synmars_runs.csv` | 2 runs on SynMars-TW |
| `s5mars_test_class_counts.csv` | Ground-truth instances and images per class in the S5Mars test set |
| `s5mars_sensitivity_*.csv` | Mask AP of the 38 main runs per camera (`ML` left, `MR` right), minimum instance area, and with void-aware matching; `tab_sensitivity.py` builds the table |
| `complexity.csv` | Parameters, GFLOPs, speed and memory on one Tesla T4 |
| `bootstrap_images.npz`, `bootstrap_sols.npz` | AP of the 23 runs on 2,000 resamples of the test images / of the sols |
| `reproduce_tables.py` | Rebuilds the tables and statistics into `derived/`; `--check` compares them with `reference/` |
| `reference/` | The tables of the paper (`tab_*.tex`; `tab_synmars.tex` is not in the paper) and statistics quoted in its text (`text_values.csv`) |
| `figures/` | Scripts of the seven data figures. `figures/data/` holds intermediate results that need the saved detections |

One row is one training run. `run_id` is `<dataset>_<configuration>_s<seed>` and names the config in `../training/configs/`.
`configuration` is the name in the paper, and `reported_in` says where the paper uses the run. `cell` and `legacy_id` are
the codes used during the project; `../README.md` has the full table of names.

**Measures** are `<split>_<quantity>[<class>]`, in percent:

- `val`, `test` (S5Mars: 800 images), `test_easy` (406 images). `test_mask_AP_hard_without_hole` covers the 394 `hard` images.
- `box_*`, `mask_*`: COCO AP (AP, AP50, AP75, APs, APm, APl), per class, and over thing / stuff classes.
- `mask_AP_without_hole`, `mask_AP_instance_weighted`: the two companions of class-mean AP in the paper.
- `voidaware_*`: AP after clipping predictions to labeled pixels.
- `mIoU_tau<t>`: map from masks with a score of at least t; `mIoU_qm`: threshold-free map (no threshold).
- `PQ_thr<t>`, `PQ_th_*`, `PQ_st_*`: panoptic quality at score threshold t, over all / thing / stuff classes.
- `DECE_*`, `precision_*`, `recall_*`, `detections_*`: calibration and detection counts for scores of at least 0.30.
- `rock_AR_*`: average recall of *rock* by COCO size range.
- `xs_ai4_*`: transfer to the AI4MARS test set without training on AI4MARS.

An empty field means that the value does not exist or was not computed; the `note` column names the larger gaps. The 29 runs of the
overlap experiment have mask AP only, except for the file above. Void-aware AP of YOLO11m-seg has three decimals.

**Overlap experiment.** `training_list` is `clean`, `seen1` or `seen2` (`../splits/overlap/`), and YOLO11m-seg uses an input of 512 pixels here, not 576. `../training/score_overlap.py` computes such rows
from detections. `test_images` is the test half (`h1`,
`h2`), or its part with at least 10% of the frame visible in an image of the other half (`_vis`) or less (`_novis`). Halves that are in
the training list of a run are left out. Compare `seen1` with `clean` on `h2`, and `seen2` with `clean` on `h1`.

`even1` and `even2` are control lists with about as many sols as `clean` (addendum of `analysis_plan.md`). Compare `even1` with `clean` and
`seen1` on `h2`, and `even2` with `clean` and `seen2` on `h1`.

**Notes**

- `s5_Base_s2024`: PQ and the threshold sweep come from a second evaluation of the same checkpoint. The tables include them.
- `ai4_Base_s42_testsel`: void-aware AP and IoU are only available with two decimals.
- `ai4_Base+MW-prime_s42_testsel`: re-evaluated with the current code (mask AP 9.38; the first evaluation gave 9.36).
- `*_testsel`: the checkpoint was selected on the test images, so the values are optimistic. Their merged instance labels are not made
  by the scripts in `../training/`.
- The cross-sensor values have two decimals, as written by the evaluation script.
- Intervals in `figures/data/variance_*.csv` were computed once by resampling; the scripts recompute the point estimates of
  the seed shares and of the differences and stop if they do not agree.
