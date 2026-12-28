#!/usr/bin/env bash
# One training run from a config: environment, data conversion, training, evaluation.
# Usage: bash training/run.sh training/configs/s5_Base+W_s42.json      (needs a CUDA GPU, internet access and the dataset)
#
# One run per working folder: start with an empty /kaggle/working. Interrupted runs continue if the script is started again.
# For the lists of the overlap experiment (train_list in the config) use the scores in overlap_scores.csv, not those in
# eval_summary.json: the test file holds both halves, and in all lists but "clean" one of them is in the training list.
#
# These are the commands of the original notebooks in one file, tested with shortened runs (see README.md).
# The scripts expect the Kaggle layout: datasets under
# /kaggle/input and a writable /kaggle/working (create both, e.g. as links, on another machine).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CONFIG="$(realpath "$1")"
WORK=/kaggle/working
get() { python -c "import json,sys; c=json.load(open('$CONFIG'))['run_config']; print(c.get('$1', '$2'))"; }
ID="$(get run_id none)"
case "$ID" in *_testsel) echo "$ID: the merged instance labels of this first round are not made by these scripts, see README.md"; exit 1 ;; esac
STAMP="$WORK/.run_id"      # files of another run in $WORK would be reused without notice
if [ -f "$STAMP" ] && [ "$(cat "$STAMP")" != "$ID" ]; then echo "$WORK holds files of $(cat "$STAMP"); empty it first"; exit 1; fi
echo "$ID" > "$STAMP"

LIST="$(get train_list published)"; if [ "$LIST" != published ]; then python "$HERE/prep_overlap_lists.py" "$LIST"; fi
if [ "$(get model none)" != none ]; then            # YOLO11m-seg (Ultralytics is AGPL-3.0)
    python -c "import json; json.dump(json.load(open('$CONFIG'))['run_config'], open('$WORK/yolo_run_config.json', 'w'), indent=2)"
    pip install -q ultralytics==8.3.253 pycocotools
    python "$HERE/prep_s5mars.py"
    python "$HERE/yolo_s5mars.py"
    if [ "$LIST" != published ]; then python "$HERE/score_overlap.py" --list "$LIST" --gt "$WORK/s5mars_test_coco.json" --dt "$WORK/run_output/yolo_test_results.json" --out "$WORK/run_output/overlap_scores.csv"; fi
    exit 0
fi

python -c "import json; json.dump(json.load(open('$CONFIG'))['run_config'], open('$WORK/mars_run_config.json', 'w'), indent=2)"
DATASET="$(get dataset s5mars)"; ARCH="$(get arch maskdino)"; OUT="$(get output_dir $WORK/run_output)"
if [ "$ARCH" = mask2former ]; then
    REPO="$WORK/Mask2Former"; bash "$HERE/setup_m2f.sh"
else
    REPO="$WORK/MaskDINO"; INIT_HID="$(get init_hid 2048)" bash "$HERE/setup_maskdino.sh"; python "$HERE/patch_maskdino.py" "$REPO"
fi
python "$HERE/prep_$DATASET.py"
if [ "$(get gray False)" = True ]; then python "$HERE/make_grayscale_s5mars.py"; fi

cp "$HERE"/{mars_data,train_mars,eval_mars,evaluate_zeroshot_ai4mars,check_init}.py "$REPO"/
cd "$REPO"
if [ "$ARCH" = mask2former ] || [ "$(get init_hid 2048)" = 1024 ]; then CUDA_VISIBLE_DEVICES=0 python check_init.py; fi
GPUS="$(python -c 'import torch; print(max(1, torch.cuda.device_count()))')"      # the paper used two T4 GPUs
RESUME=""; if [ -f "$OUT/last_checkpoint" ]; then RESUME=--resume; fi
if [ ! -f "$OUT/TRAINING_COMPLETE" ]; then python train_mars.py --num-gpus "$GPUS" --max-hours 1000 $RESUME; fi
CUDA_VISIBLE_DEVICES=0 python eval_mars.py --weights "$OUT/model_best.pth" --out-dir "$OUT/eval"
if [ "$LIST" != published ]; then python "$HERE/score_overlap.py" --list "$LIST" --gt "$WORK/s5mars_test_coco.json" --dt "$OUT/eval/s5mars_test/coco_instances_results.json" --out "$OUT/overlap_scores.csv"; fi
if [ "$DATASET" = s5mars ] && [ "$ARCH" = maskdino ] && [ "$(get init_hid 2048)" = 2048 ]; then      # not run for Base-full
    FLAGS="$(python -c "import json; r=json.load(open('$WORK/mars_run_config.json')); print(' '.join('--'+k for k in ('ptpe','pgcp','ggce') if r.get(k)))")"
    CUDA_VISIBLE_DEVICES=0 python evaluate_zeroshot_ai4mars.py --ckpt "$OUT/model_best.pth" --out-json "$OUT/eval/zeroshot_ai4mars.json" $FLAGS
fi
