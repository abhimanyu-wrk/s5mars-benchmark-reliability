"""relieval: reliability checks for COCO-format instance-segmentation comparisons.

matching     one COCOeval pass per model, reusable for reweighted (bootstrap) AP
ap           per-class AP with ground-truth counts, class-mean / rare-class / instance-weighted summaries
void         void-aware AP: clip predictions to the labeled pixels
semantic     threshold-free (query-marginal) and thresholded semantic maps from instance outputs, mIoU
bootstrap    image, cluster (e.g. acquisition day) and seed x image hierarchical bootstrap
stats        Welch, paired, TOST, Holm, two-way (2x2) model on per-seed scores
calibration  detection expected calibration error (D-ECE)
overlap      duplicate entries and image / group overlap between split files
"""
from .ap import instance_weighted_ap, per_class_ap, summarize_ap
from .bootstrap import bootstrap_class_ap, cluster_ids, contrast_intervals
from .calibration import detection_ece
from .matching import Matches, class_ap, load_coco, load_results, match
from .overlap import check_splits
from .semantic import (confusion_counts, mean_iou, query_marginal,
                       query_marginal_from_instances, rasterize)
from .stats import holm, paired, tost, two_by_two, welch
from .void import clip_predictions, labeled_from_gt, labeled_from_png

__version__ = "1.0.0"
