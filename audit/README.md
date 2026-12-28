# Audit of shared ground and label agreement in S5Mars

Code behind the scene-overlap counts, `../splits/scene_links.csv` and the label-agreement figures. CPU only. Needs Python 3.9 or
later with `numpy` and `opencv-python` (4.5 or later, SIFT included), and the S5Mars dataset (not included).

```bash
python match_scenes.py     --data S5Mars_data --out work                  # or --data s5marsdataset.zip
python visible_fraction.py --links work/links.csv --data S5Mars_data      # published lists
python visible_fraction.py --links work/links.csv --lists ../splits/soldisjoint
python label_agreement.py  --data S5Mars_data --work work
```

`--data` takes the folder with `images/`, `labels/` and `split/`, or the zip file. The full run matches about 600,000 image pairs
and needs roughly half an hour on six cores. For a quick test add `--limit-sols 300 316` (520 images, 7 minutes with
three workers).

The counts for the published lists can also be obtained without matching anything:

```bash
python visible_fraction.py --links ../splits/scene_links.csv --data S5Mars_data
```

## Method

**Features.** Each image is reduced to 512 px width. Up to 600 SIFT keypoints (contrast threshold 0.01) are described with
RootSIFT.

**Candidate pairs.** All pairs at most 3 sols apart; pairs with a thumbnail correlation (64 x 64 px, gray) of at least 0.90 or among
the 10 highest of either image; pairs with a Hamming distance of at most 10 for either of two 64-bit perceptual hashes; and the 30
nearest untested neighbors of each image by a VLAD global descriptor (64 visual words), at any sol distance. This gives 599,779 of
the 18 million pairs.

**Verification.** Mutual nearest neighbors that pass the ratio test (0.8), then a similarity transform (shift, rotation, scale) by
RANSAC with a tolerance of 4 px at 512 px width. Scales outside 0.15-7 are rejected.

**Inlier threshold.** `match_scenes.py` keeps pairs with at least **12** inliers. That lower threshold was used to build the
sol-disjoint lists, where missing a link is worse than a false one. The overlap counts in the paper use at least **20**.
`visible_fraction.py` prints 12, 20, 30 and 50.

**Visible fraction.** The corners of frame A are mapped into frame B. The visible fraction of A is the area of the intersection of the
two frames divided by the mapped area of A. It describes the overlap of the frames, assumes roughly planar or distant ground, and does not
account for occlusion.

**Label agreement.** Pairs of one sequence and camera with at least 50 inliers, at least 20% of both frames shared and a scale of
0.9-1.1 (2,796 pairs; the rounded values in `../splits/scene_links.csv` give 2,825); 1,500 of them are drawn at random (fixed seed). A homography is fitted to all mutual nearest neighbors (no ratio
test, RANSAC, 2 px, at least 40 inliers) and the label map of the second frame is warped to the first. An 8-px border of the shared area is
dropped. Pixel agreement uses pixels labeled in both frames. An instance is a connected region of one class of at least 9 px; only
those completely inside the shared area count, and one is repeated if the other frame has an instance with IoU >= 0.5. Intervals come from
2,000 bootstrap resamples of the sequences. `--class-margin 8` leaves out the pixels within 8 px of a class boundary in either label map (the check in
the paper that slightly different outlines are not the reason for the disagreement).

## Checks

- On sols 300-316 this code reproduces all 1,245 links of `../splits/scene_links.csv` with identical inlier counts.
- In pairs of a left and a right Mastcam image of one sol, the median scale is 2.92; the ratio of the focal lengths is 100/34 = 2.94.
- 60 random accepted test-training pairs were inspected by an AI model with image input, in two passes, and afterwards by one of the authors, who judged the same pairs, compared the result with these answers and reported no difference (the author had seen aligned views of accepted pairs before, and the single answers were not saved); about half of them were recognized only after registration: all show the same ground. Of 40 random
  rejected pairs with similar thumbnails, at least 2 do share ground. The counts are therefore more likely too low than too high.

Pairs drawn by `label_agreement.py` depend on the order of the link file, so its results can differ slightly from the published ones.
