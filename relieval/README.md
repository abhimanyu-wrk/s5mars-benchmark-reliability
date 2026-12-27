# relieval

Checks for whether a difference in COCO instance-segmentation AP is real. Works with any ground truth and result files in
COCO format. Needs NumPy, SciPy and pycocotools (and OpenCV to read label maps).

```bash
pip install ./relieval          # or: pip install "./relieval[labels,test]"
pytest relieval                 # about 10 s, synthetic data only
```

## Command line

```bash
# Per-class AP with ground-truth counts; class mean with and without rare classes; instance-weighted AP
relieval ap --gt test.json --dt results.json --rare hole          # or --rare-below 20

# Void-aware AP: clip the predictions to labeled pixels, then score as usual
relieval void-clip --gt test.json --dt results.json --labels labels/ --ignore 0 255 --min-area 9 --out clipped.json
relieval ap --gt test.json --dt clipped.json

# Threshold-free (query-marginal) and thresholded mIoU from instance results
relieval qm --gt test.json --dt results.json --labels labels/ --label-offset 1

# Bootstrap interval of an AP difference between two groups of seeds: images, or clusters such as acquisition sols
relieval bootstrap --gt test.json --a a_s1.json a_s2.json a_s3.json --b b_s1.json b_s2.json b_s3.json
relieval bootstrap --gt test.json --a a_*.json --b b_*.json --cluster-regex '^(\d{4})M[LR]'

# Welch, paired and equivalence (TOST) tests on per-seed scores
relieval compare --a 47.81 46.92 46.17 --b 45.74 46.32 45.08 --paired --margin 1.0

# Duplicates and overlap between split files, and shared groups (here: sols)
relieval overlap train=train.json val=val.json test=test.json --group-regex '^(\d{4})M[LR]' --strict

# Detection calibration error
relieval calibration --gt test.json --dt results.json --min-score 0.3
```

The Python functions are listed in `relieval/__init__.py`; Holm correction (`holm`) and the 2x2 two-way model
(`two_by_two`) are available from Python only.

## Notes

- **AP values equal pycocotools.** The tests compare them, including AP on a test set with duplicated images.
- **The bootstrap matches once per model.** COCO matching is done within an image, so AP on a resampled test set is AP with
  image weights.
- **Query-marginal maps from result files are an approximation.** The exact form (`query_marginal`) needs every query's
  class probabilities and soft masks. Result files hold binary masks of the top detections only. The values in the paper
  use the exact form at inference time (`training/eval_mars.py`).
- **`void-clip` without `--labels`** takes the union of the ground-truth masks as the labeled area. Regions that the
  conversion to COCO dropped then count as unlabeled.
- **With three to five seeds, bootstrap intervals over seeds are too narrow.** Report the Welch interval next to them.
