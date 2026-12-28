# Corrected S5Mars split files

The split files distributed with S5Mars (`S5Mars_data/split/{train,val,test}.json`) overlap. The last 200 entries of
`train.json` (positions 4,800-4,999, counting from 0) repeat the 200-entry validation list in the same order, except at 11
positions. As a result 189 validation images and 6 test images are also training images, 2 test images are also validation
images, 3 training images are listed twice, and 200 released images are in no list. The first 4,800 training entries share no
image with the validation or test list.

Every file here is a JSON list of strings such as `"easy/0045MR0002080010102583E01_DXXX"`, the format of the original files.
Each split uses all 6,000 images once.

| Folder | train | val | test | Purpose |
|---|---|---|---|---|
| `dedup` | 4,991 | 209 | 800 | Evaluate models **already trained** on the official list. Validation = the 9 official validation images that are in neither the training nor the test list + the 200 unlisted images, so no such model was trained on them. The test list is unchanged; its 6 images that are also in the official training list were seen by those models. |
| `dedup_tail` | 5,002 | 198 | 800 | Train new models while staying closest to the official validation list. Training = first 4,800 official entries + the 2 tail entries found nowhere else + the 200 unlisted images; validation = official list minus the 2 test images. Do not use it to select or calibrate models trained on the official list. |
| `soldisjoint` | 4,901 | 300 | 799 | Measure performance on sols that are not in the training list. No sol, and no scene group, is shared between lists. |

`dedup` and `dedup_tail` remove repeated images only. Their lists still share most sols, and many test frames partly show
ground that is also visible in a training frame. The 200 unlisted images are simpler than the rest (11.6 against 16.6 labeled
instances per image, one quarter to one third of the usual `rock` count), so the `dedup` validation set is not a miniature of
the test set: scores on the two are not interchangeable. Use `soldisjoint` when that matters. It separates days, **not sites**: the rover often stays at one place for many sols. According to
the index tables of the NASA Planetary Data System (site and drive number per image, `rover_positions.csv`) and the published rover
positions (NASA waypoints of the traverse), 541 of its 799 test images (68%) were taken within 5 m of a position from which the training
list also has images, taken on other sols (55% without Rocknest).
`rover_positions.csv`: first 22 characters of the image name, `ROVER_MOTION_COUNTER` site and drive, and whether the position is a
published waypoint (`exact`), lies between two waypoints of the site (`interpolated`), or is unknown (`none`). Easting and northing
are in meters. `python position_shares.py` prints the shares within 1 to 50 m. Scores at places the rover has never visited may be lower. Its test set is new, so its scores are
not comparable with published S5Mars results, and models trained on the official list must be retrained for it.

## Lists of the overlap experiment (`overlap/`)

`clean.json` is the training list of `soldisjoint`. The 799 test images are divided within sols into two halves (`test_h1`, 400 images;
`test_h2`, 399). `seen1` and `seen2` contain one half each, in place of the same number of images of the clean list with the same
instances per class, folder and camera. `val.json` is the validation list of `soldisjoint` and serves all runs. A model
trained on `seen1` or `even1` is scored on `test_h2`, one trained on `seen2` or `even2` on `test_h1`. `even1` and `even2` are control lists. They add the same halves, but mostly whole sols are removed, so that the number of
sols stays close to that of the clean list (269 and 270 against 263; `seen1` and `seen2` have 358 and 356). `check_splits.py` checks
these properties except the class counts, which need the labels.

## Scene groups

`scene_links.csv` lists the 10,248 image pairs that share visible ground according to local-feature matching (RootSIFT, mutual
nearest neighbors, ratio 0.8, RANSAC similarity transform, at least 12 inliers at 512-px width; the overlap counts in the paper use the stricter limit of 20): inlier count, share of each
frame visible in the other, and scale. Candidates were all pairs at most 3 sols apart, all pairs with similar thumbnails or
perceptual hashes, and the 30 nearest neighbors of each image by a global descriptor, about 600,000 of 18 million pairs.
`scene_groups.json` maps every image to a group: sols are merged when any link joins them (245 groups from 419 sols).
Links can be missed, mainly for low-texture frames or large viewpoint changes, and a few may be false.

`soldisjoint` was chosen by simulated annealing over the groups (40 seeds, seed 3 kept), with targets on image count, instances
per class, easy/hard folder, camera and sol range. Rare classes were favored: 30 `hole` and 51 `trace` test instances,
against 12 and 30 in the official test list. The 30 `hole` instances still come from only 6 scene groups, 21 of them from one.

## Check

    python check_splits.py                                  # standard library only
    python check_splits.py --official S5Mars_data/split     # also reports the official lists
    python check_splits.py --images S5Mars_data             # also checks that the files exist

Images and labels are not included; obtain them from the S5Mars authors.
