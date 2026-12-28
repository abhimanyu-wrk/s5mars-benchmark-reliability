<!-- Copy of the plan. Parts A to C are unchanged. In the addendum, the first sentence and the title were reworded for this package; the design,
the questions, and the analysis are unchanged. The script analysis/overlap_splits.py named in it needs the label maps and project files that
are not part of this package; the lists it produced are in ../splits/overlap/.
The 89% given in the plan for the published lists should read 88% (706 of 800 test images). The addendum at the end was added on 27 December. -->
# Analysis plan for the runs started 26 December 2026, 16:30 UTC (written before any result was available)

## A. Effect of overlap between training and test ground
Lists: `release/splits/overlap/` (built by `analysis/overlap_splits.py`). `clean`, `seen1`, `seen2` have 4901 images each and the same
instance count for every class. Test half H2 is scored for `seen1` against `clean`; H1 for `seen2` against `clean`. Same test images
in each comparison. Validation (selection) list is the same for all and shares no sol with any other list.
- Runs: YOLO11m-seg, seeds 42, 123, 2024, 7, 99, all three lists (15 runs). Mask2Former, seeds 42, 123, `clean` and `seen1` (4 runs).
- Primary outcome: mask AP, mean over classes. YOLO: per seed, mean of the two halves of AP(seen) - AP(clean); mean over 5 seeds with
  95% t interval (4 df), and two-sided paired t-test.
- Secondary: AP without `hole`; per class; test images with >= 10% visible ground against the others; Mask2Former difference on H2
  (2 seeds: values only, no test). Image resampling by sol for the uncertainty from the test images.
- Reported whatever the sign or size. Overlap here is weaker than in the published lists (67% against 89% of test images with at least
  10% visible ground), so the effect is not an estimate for the published lists.

## B. Base with the checkpoint that matches its config (seeds 42, 123, 2024, 7, 99; published lists)
- Mean and seed SD of validation and test AP, with and without `hole`, next to the original five Base runs. SD ratio with F interval.
- Question: does the seed noise reported in the paper depend on the wrong starting weights? Also Base against Mask2Former.

## C. Other families, published lists
- Mask2Former seeds 2024, 7, 99 added to 42, 123 (5 seeds). YOLO11m-seg at input 576 (shorter side about 512), 5 seeds, replaces the
  two runs at 512 in the family comparison. Welch intervals.

Runs that fail for technical reasons are repeated if time allows; no run is dropped because of its score. Deadline 28 December, 10:30 UTC.

# Addendum of 27 December 2026 (written before its runs were started, after the results of parts A to C were known)

An internal check of the draft showed that the `seen` lists also contain more sols than `clean` (358 and 356 against 263), because most removed
images came from sols that keep other images. More variety alone could raise the scores.

- Lists `even1`, `even2`: as `seen1`, `seen2` (same added test half, 4901 images, same counts per class, folder and camera within one
  instance), but mostly whole sols are removed, so that the lists have 269 and 270 sols.
- Runs: YOLO11m-seg, input 512, seeds 42, 123, 2024, 7, 99, both lists (10 runs). Same settings, validation list and scoring as in part A.
- Question 1 (main): AP(even) - AP(clean), per seed the mean of the two halves, 95% t interval over five seeds and paired t test. If the
  gain of part A came only from the larger number of sols, this difference would be near zero.
- Question 2: AP(seen) - AP(even), the same way: the part that may come from the number of sols.
- Also without `hole` and for the six frequent classes. Reported whatever the result. Seeds that do not finish in time are reported as missing.
