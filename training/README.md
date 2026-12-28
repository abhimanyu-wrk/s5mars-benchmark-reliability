# Training and evaluation code

| File | Purpose |
|---|---|
| `configs/<run_id>.json` | One file per reported run: seed, modules, loss weights, schedule, input size, initialization, selected checkpoint (not for YOLO11m-seg, whose library keeps only the best one). The scripts read only the `run_config` block. Schedule and input size of Mask DINO and Mask2Former come from `PRESETS` in `mars_data.py`; changing `schedule` or `input` in a config has no effect. |
| `run.sh` | Runs one config from setup to evaluation. |
| `check_init.py` | Compares the model with its pretrained checkpoint and stops if they do not fit. |
| `prep_overlap_lists.py` | Selects a training list of the overlap experiment. |
| `score_overlap.py` | Scores the two test halves of that experiment separately. |
| `setup_maskdino.sh`, `setup_m2f.sh` | Clone and build Detectron2 and Mask DINO or Mask2Former, and download the COCO initialization weights. |
| `mars_modules.py` | The refinement modules, the loss weightings, and the switches of the controls. |
| `patch_maskdino.py` | Wires these modules into a clean Mask DINO checkout by exact string replacement. |
| `prep_s5mars.py`, `prep_ai4mars.py`, `prep_synmars.py` | Label maps to COCO polygons (one instance per connected component); AI4MARS validation split. |
| `mars_data.py`, `train_mars.py`, `eval_mars.py` | Dataset presets, training, and evaluation (COCO AP, void-aware AP, thing/stuff AP, mIoU, PQ). |
| `evaluate_zeroshot_ai4mars.py` | S5Mars checkpoints on AI4MARS (transfer to another camera). |
| `make_grayscale_s5mars.py` | Grayscale copy of S5Mars for the grayscale control. |
| `yolo_s5mars.py` | YOLO11m-seg, scored with the same COCO protocol. |
| `VERSIONS.md`, `requirements-training.txt`, `sessions.csv` | Software versions, and the start time of every training session of Mask DINO and Mask2Former. |

## Names in the code

| Paper | Class in `mars_modules.py` | Option in `run_config` |
|---|---|---|
| Texture module | `PTPE` | `ptpe` |
| Context module | `PGCP` | `pgcp`; without its FFN: `pgcp_ffn: false` |
| Query memory | `GGCE` | `ggce` |
| Refinement modules (M) | all three | `ptpe`, `pgcp`, `ggce` |
| Loss weighting (W) | `StaticPriorWeighter` | `static_prior` with `w_det`, `w_seg`; for one group of losses `w_ce`, `w_box` |
| Learned weighting (W′) | `AMWS` | `amws` |
| Identity initialization | factors `ls_gamma` | `zero_init` |

The class names are those of the original code, because the parameter names in the checkpoints follow them. The same holds
for the switches `USE_PTPE`, `USE_PGCP`, `USE_GGCE`, `USE_AMWS` and `USE_STATIC_PRIOR` that `patch_maskdino.py` adds.

## What to know before a rerun

- **One run per working folder.** `run.sh` stops if `/kaggle/working` holds files of another run. If you start the scripts one by one,
  empty the folder between runs: weights, COCO files and finished trainings are reused.
- **Overlap experiment.** The test file holds both halves, and all lists except `clean` contain one of them. Use the output of
  `score_overlap.py`; the AP over the whole test file in `eval_summary.json` is not a test result.
- **`ai4_*_testsel` cannot be repeated with these scripts.** In this first round all regions of a class in an image formed one instance, no
  validation images were held out, and the checkpoint was selected on the test images. `prep_ai4mars.py` makes the labels of the
  second round, so `run.sh` stops for these two configs.
- **What was tested.** The runs in the paper used the commands of `run.sh` as notebook cells on Kaggle (two Tesla T4 GPUs). On 28 December
  2026 we cloned this repository (commit `4ea1c70`) on Kaggle and ran `run.sh` from setup to evaluation with three shortened
  configs: `s5_Base+MW_s42` and `s5_Mask2Former_s42` (300 iterations, evaluation on 40 images per split) and `ov_YOLO11m-seg_seen1_s42`
  (one epoch, full evaluation). All three finished without an error. No full-length run was repeated with `run.sh`.
- **Source commits are inferred.** The first 40 runs cloned the main branches of Detectron2, Mask DINO and Mask2Former (later runs used fixed commits). The setup
  scripts now check out the commits that were the newest at the time; see `VERSIONS.md`. `patch_maskdino.py` stops with an
  error if a target string is missing.
- **The COCO weights of Mask DINO do not fit completely.** The runs use the upstream config `maskdino_R50_bs16_50ep_3s.yaml`
  (hidden width 1024 in the encoder, three feature levels), but the checkpoint `..._hid2048_3sd1_...`, which upstream lists
  for `maskdino_R50_bs16_50ep_3s_dowsample1_2048.yaml`. According to the logs, 85 tensors have other shapes and were not
  loaded. They have 4.9M of the 43.8M parameters: the feed-forward layers and the sampling and attention weights in the
  encoder, the same weights in the cross-attention of the decoder, two input projections, the level embedding, and the class
  layers. They start from random values in all Mask DINO runs of the first series, so its configurations are treated alike. Mask2Former loses
  only its class layer. The checkpoint for the config used is `maskdino_r50_50ep_300q_hid1024_3sd1_...`. The five Base-full runs use it
  (`init_hid: 1024`); only the class layers (4,627 parameters) do not fit. `check_init.py` finds such errors before training.
- **Later runs.** The YOLO11m-seg runs with input 576 and those of the overlap experiment were trained several per session by a
  notebook with the same training command, prediction and scoring functions as `yolo_s5mars.py`, but without its speed test and AP of thing and stuff
  classes. That notebook is not included. It kept a separate image folder per training list and a separate output folder per run, and
  its logs show 4,997 training images for the published and 4,901 for the other lists. These YOLO11m-seg runs have no entry in
  `sessions.csv`. The Mask DINO and Mask2Former runs used the scripts of this folder.
- **Earlier runs.** Sixteen runs were trained with separate scripts per dataset, which `train_mars.py` generalizes: the runs of
  Base, Base+W, Base+M and Base+MW with seed 42, `s5_Base_s123`, `s5_Base_s2024`, the three Base+MW′ runs, the three controls
  that add single modules, both SynMars-TW runs and the two test-selected AI4MARS runs. Model, data and schedule settings are
  the same, and all but `ai4_Base_s42_testsel` were re-evaluated with `eval_mars.py`.
- **Removed code.** Options that no reported run uses were removed from the scripts. Otherwise the code has the same syntax
  tree as the original, apart from comments, messages, private file paths and these later safeguards: `prep_s5mars.py` reads the lists from the
  dataset folder (the runs read an identical copy from Hugging Face), the evaluators warn about test images in the training list, and
  `yolo_s5mars.py` empties its image folder, names its output by run and takes the number of GPUs from the machine. Some runs used earlier versions of
  `train_mars.py`, `eval_mars.py` and `mars_modules.py`, which lacked switches that are off by default.
- **BatchNorm in the texture module.** Validation during training ran on two GPUs. The module contains a BatchNorm layer whose
  running statistics are kept per GPU, while the checkpoint stores those of the first GPU. This probably explains why the
  validation AP seen during training (`in_training_mask_AP`) and the AP of the saved checkpoint (`offline_mask_AP`) differ
  for models with this module (by up to 0.6 pp, `s5_Base+M_s99`) and agree within 0.02 pp for all other S5Mars models. The
  checkpoint was selected with the first value; the paper reports the second.

`train_mars.py` adapts the instance dataset mapper of Mask DINO / Detectron2 (Apache-2.0); see `THIRD_PARTY.md`.
