"""Training of Mask DINO (with or without the modules) and Mask2Former on S5Mars, SynMars-TW and AI4MARS, in one or more sessions.

Behaviour is identical to the original train_s5mars.py / SynMars / AI4MARS scripts
(LSJ + Martian photometric jitter, AMP, best-on-val checkpointing, Kaggle time-limit
hook); dataset settings come from mars_data.PRESETS and run settings from
/kaggle/working/mars_run_config.json.
"""
import copy
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mars_data

RUN = mars_data.load_run_cfg()
P = mars_data.preset(RUN["dataset"])
# arch = "maskdino" (all Base runs, with and without W, M) or "mask2former"
ARCH = RUN.get("arch", "maskdino")
REPO = "/kaggle/working/Mask2Former" if ARCH == "mask2former" else "/kaggle/working/MaskDINO"
sys.path.insert(0, REPO)

import torch
import torch.distributed as dist
import torch.nn.parallel
import detectron2.engine.defaults
import detectron2.utils.comm as comm

_orig_ddp = torch.nn.parallel.DistributedDataParallel


class PatchedDDP(_orig_ddp):
    def __init__(self, *args, **kwargs):
        kwargs["find_unused_parameters"] = True
        super().__init__(*args, **kwargs)


torch.nn.parallel.DistributedDataParallel = PatchedDDP
detectron2.engine.defaults.DistributedDataParallel = PatchedDDP

from detectron2.engine import default_argument_parser, launch, default_setup, hooks, HookBase
from detectron2.config import get_cfg
from detectron2.data import build_detection_train_loader, detection_utils as utils, transforms as T
from detectron2.evaluation import COCOEvaluator
from detectron2.projects.deeplab import add_deeplab_config
if ARCH == "mask2former":
    from mask2former import add_maskformer2_config as add_arch_config
    from mask2former import COCOInstanceNewBaselineDatasetMapper
    from mask2former.data.dataset_mappers.coco_instance_new_baseline_dataset_mapper import convert_coco_poly_to_mask
else:
    from maskdino.config import add_maskdino_config as add_arch_config
    from maskdino import COCOInstanceNewBaselineDatasetMapper
    from maskdino.data.dataset_mappers.coco_instance_new_baseline_dataset_mapper import convert_coco_poly_to_mask
from train_net import Trainer


class GracefulTimeLimitStop(Exception):
    pass


class KaggleTimeLimitHook(HookBase):
    def __init__(self, max_hours=10.6, check_period=50):
        self.start_wall = time.monotonic()
        self.max_seconds = max_hours * 3600.0
        self.check_period = check_period

    def after_step(self):
        next_iter = self.trainer.iter + 1
        if next_iter >= self.trainer.max_iter or (next_iter % self.check_period != 0):
            return
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        should_stop = 0
        if comm.is_main_process():
            elapsed = time.monotonic() - self.start_wall
            if elapsed >= self.max_seconds:
                should_stop = 1
                print(f"\n[TimeLimit] {elapsed/3600:.2f}h reached at iter {next_iter}; saving resumable checkpoint.")
        if comm.get_world_size() > 1 and dist.is_available() and dist.is_initialized():
            flag = torch.tensor([should_stop], dtype=torch.int32, device=device)
            dist.broadcast(flag, src=0)
            should_stop = int(flag.item())
        if should_stop == 1:
            if comm.is_main_process():
                self.trainer.checkpointer.save(f"model_{self.trainer.iter:07d}")
            comm.synchronize()
            raise GracefulTimeLimitStop(f"Paused at iteration {next_iter}.")


class MarsDatasetMapper:
    """MaskDINO LSJ mapper + mild photometric jitter before resize/crop (unchanged from originals)."""

    def __init__(self, cfg, is_train=True):
        self.is_train = is_train
        self.base_mapper = COCOInstanceNewBaselineDatasetMapper(cfg, is_train)
        self.tfm_gens = self.base_mapper.tfm_gens
        self.img_format = cfg.INPUT.FORMAT
        self.photo_augs = [
            T.RandomBrightness(0.85, 1.15),
            T.RandomContrast(0.85, 1.15),
            T.RandomSaturation(0.85, 1.15),
        ] if is_train else []

    def __call__(self, dataset_dict):
        if not self.is_train:
            return self.base_mapper(dataset_dict)
        dataset_dict = copy.deepcopy(dataset_dict)
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)
        if np.random.rand() < 0.5:
            image, _ = T.apply_transform_gens(self.photo_augs, image)
        padding_mask = np.ones(image.shape[:2])
        image, transforms = T.apply_transform_gens(self.tfm_gens, image)
        padding_mask = transforms.apply_segmentation(padding_mask)
        padding_mask = ~padding_mask.astype(bool)
        image_shape = image.shape[:2]
        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        dataset_dict["padding_mask"] = torch.as_tensor(np.ascontiguousarray(padding_mask))
        if "annotations" in dataset_dict:
            for anno in dataset_dict["annotations"]:
                anno.pop("keypoints", None)
            annos = [
                utils.transform_instance_annotations(obj, transforms, image_shape)
                for obj in dataset_dict.pop("annotations")
                if obj.get("iscrowd", 0) == 0
            ]
            from detectron2.structures import PolygonMasks

            instances = utils.annotations_to_instances(annos, image_shape)
            if not instances.has("gt_masks"):
                instances.gt_masks = PolygonMasks([])
            instances.gt_boxes = instances.gt_masks.get_bounding_boxes()
            instances = utils.filter_empty_instances(instances)
            h, w = instances.image_size
            if hasattr(instances, "gt_masks"):
                instances.gt_masks = convert_coco_poly_to_mask(instances.gt_masks.polygons, h, w)
            dataset_dict["instances"] = instances
        return dataset_dict


class PersistentBestCheckpointer(hooks.BestCheckpointer):
    """BestCheckpointer whose best value survives multi-session resume."""

    def __init__(self, eval_period, checkpointer, val_metric, mode="max", file_prefix="model_best", output_dir=""):
        super().__init__(eval_period, checkpointer, val_metric, mode=mode, file_prefix=file_prefix)
        self._state_file = os.path.join(output_dir, f"{file_prefix}_metric.json")
        records = []
        if os.path.exists(self._state_file):
            try:
                st = json.load(open(self._state_file, encoding="utf-8"))
                records.append((float(st["best_metric"]), int(st.get("best_iter", 0))))
            except Exception:
                pass
        mf = os.path.join(output_dir, "metrics.json")
        if os.path.exists(mf):
            try:
                for line in open(mf, encoding="utf-8"):
                    rec = json.loads(line)
                    if rec.get(val_metric) is not None and not np.isnan(float(rec[val_metric])):
                        records.append((float(rec[val_metric]), int(rec.get("iteration", 0))))
            except Exception:
                pass
        if records:
            self.best_metric, self.best_iter = max(records, key=lambda x: x[0])
            print(f"[BestCheckpointer] seeded best {val_metric}={self.best_metric:.4f} @ {self.best_iter}")

    def _best_checking(self):
        prev = self.best_metric
        super()._best_checking()
        if self.best_metric is not None and self.best_metric != prev:
            try:
                json.dump({"best_metric": float(self.best_metric),
                           "best_iter": int(self.best_iter if self.best_iter is not None else self.trainer.iter)},
                          open(self._state_file, "w", encoding="utf-8"))
            except Exception:
                pass


class MarsTrainer(Trainer):
    def __init__(self, cfg, max_hours=10.6):
        self.max_hours = max_hours
        super().__init__(cfg)

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, f"inference_{dataset_name}")
        return COCOEvaluator(dataset_name, output_dir=output_folder)

    @classmethod
    def build_model(cls, cfg):
        model = super().build_model(cfg)
        if ARCH == "mask2former" and RUN.get("static_prior", False):
            # Fixed loss weighting (W) on Mask2Former: scale only the loss weights (classification by w_det,
            # mask BCE + Dice by w_seg); the Hungarian matching costs were fixed at construction and are unchanged.
            wd = model.criterion.weight_dict
            w_det, w_seg = float(RUN.get("w_det", 1.25)), float(RUN.get("w_seg", 0.85))
            for k in list(wd):
                if k.startswith("loss_ce"):
                    wd[k] = wd[k] * w_det
                elif k.startswith("loss_mask") or k.startswith("loss_dice"):
                    wd[k] = wd[k] * w_seg
            if comm.is_main_process():
                print(f"[loss weighting / Mask2Former] w_det={w_det} w_seg={w_seg} -> "
                      f"loss_ce={wd.get('loss_ce')} loss_mask={wd.get('loss_mask')} loss_dice={wd.get('loss_dice')} "
                      f"({len(wd)} weighted terms)")
        return model

    @classmethod
    def build_train_loader(cls, cfg):
        if cfg.INPUT.DATASET_MAPPER_NAME == "coco_instance_lsj":
            return build_detection_train_loader(cfg, mapper=MarsDatasetMapper(cfg, True))
        return super().build_train_loader(cfg)

    def build_hooks(self):
        ret = super().build_hooks()
        for i, h in enumerate(ret):
            if isinstance(h, hooks.PeriodicCheckpointer):
                ret[i] = hooks.PeriodicCheckpointer(self.checkpointer, self.cfg.SOLVER.CHECKPOINT_PERIOD, max_to_keep=3)
        trailing = []
        while ret and isinstance(ret[-1], hooks.PeriodicWriter):
            trailing.append(ret.pop())
        if self.cfg.DATASETS.TEST and self.cfg.TEST.EVAL_PERIOD > 0 and comm.is_main_process():
            ret.append(PersistentBestCheckpointer(self.cfg.TEST.EVAL_PERIOD, self.checkpointer, "segm/AP",
                                                  mode="max", file_prefix="model_best", output_dir=self.cfg.OUTPUT_DIR))
        ret.append(KaggleTimeLimitHook(max_hours=self.max_hours, check_period=50))
        ret.extend(reversed(trailing))
        return ret


def build_cfg(weights=None, for_training=True):
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_arch_config(cfg)
    if ARCH == "mask2former":
        cfg.merge_from_file(f"{REPO}/configs/coco/instance-segmentation/maskformer2_R50_bs16_50ep.yaml")
    else:
        cfg.merge_from_file(f"{REPO}/configs/coco/instance-segmentation/maskdino_R50_bs16_50ep_3s.yaml")
    cfg.INPUT.MASK_FORMAT = "bitmask"
    cfg.INPUT.IMAGE_SIZE = P["image_size"]
    cfg.INPUT.MIN_SCALE = 0.5
    cfg.INPUT.MAX_SCALE = 1.5
    cfg.INPUT.MIN_SIZE_TRAIN = tuple(P["min_size_train"])
    cfg.INPUT.MAX_SIZE_TRAIN = P["max_size_train"]
    cfg.INPUT.MIN_SIZE_TEST = P["min_size_test"]
    cfg.INPUT.MAX_SIZE_TEST = P["max_size_test"]
    cfg.DATASETS.TRAIN = (P["train"],)
    cfg.DATASETS.TEST = (P["val"],)
    cfg.DATALOADER.NUM_WORKERS = 2
    n_cls = len(P["classes"])
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = n_cls
    cfg.TEST.DETECTIONS_PER_IMAGE = P["num_queries"]
    if ARCH == "mask2former":
        cfg.MODEL.WEIGHTS = weights or "/kaggle/working/pretrained_weights/mask2former_r50_coco_instance.pkl"
        cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES = P["num_queries"]
        cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON = True
        cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON = False
        cfg.MODEL.MASK_FORMER.TEST.PANOPTIC_ON = False
        return _solver(cfg)
    cfg.MODEL.WEIGHTS = weights or "/kaggle/working/pretrained_weights/maskdino_r50_50ep.pth"
    cfg.MODEL.MaskDINO.NUM_CLASSES = n_cls
    cfg.MODEL.MaskDINO.NUM_OBJECT_QUERIES = P["num_queries"]
    cfg.TEST.DETECTIONS_PER_IMAGE = P["num_queries"]
    cfg.MODEL.MaskDINO.USE_PTPE = bool(RUN["ptpe"])
    cfg.MODEL.MaskDINO.USE_PGCP = bool(RUN["pgcp"])
    cfg.MODEL.MaskDINO.USE_GGCE = bool(RUN["ggce"])
    cfg.MODEL.MaskDINO.USE_AMWS = bool(RUN.get("amws", False))
    cfg.MODEL.MaskDINO.USE_STATIC_PRIOR = bool(RUN.get("static_prior", False))
    cfg.MODEL.MaskDINO.DROPOUT = 0.10
    return _solver(cfg)


def _solver(cfg):
    max_iter, steps, eval_period = P["max_iter"], tuple(P["steps"]), P["eval_period"]
    if RUN.get("smoke"):
        max_iter, steps, eval_period = 300, (200, 250), 150
    cfg.SOLVER.IMS_PER_BATCH = P["ims_per_batch"]
    cfg.SOLVER.BASE_LR = 0.0001
    cfg.SOLVER.WEIGHT_DECAY = 0.05
    cfg.SOLVER.WARMUP_ITERS = min(P["warmup"], max_iter // 4) if RUN.get("smoke") else P["warmup"]
    cfg.SOLVER.MAX_ITER = max_iter
    cfg.SOLVER.STEPS = steps
    cfg.SOLVER.GAMMA = 0.1
    cfg.SOLVER.AMP.ENABLED = True
    cfg.SOLVER.CHECKPOINT_PERIOD = 2000 if not RUN.get("smoke") else 150
    cfg.TEST.EVAL_PERIOD = eval_period
    cfg.OUTPUT_DIR = RUN["output_dir"]
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    cfg.SEED = int(RUN["seed"])
    return cfg


def main(args):
    mars_data.register_all(RUN["dataset"])
    cfg = build_cfg()
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    default_setup(cfg, args)

    if comm.is_main_process():
        json.dump(RUN, open(os.path.join(cfg.OUTPUT_DIR, "run_config.json"), "w"), indent=2)

    trainer = MarsTrainer(cfg, max_hours=args.max_hours)
    trainer.resume_or_load(resume=args.resume)
    if comm.is_main_process():
        print(f"[{RUN['run_id']}] {'RESUME' if args.resume else 'FRESH'} iter {trainer.start_iter} -> "
              f"{cfg.SOLVER.MAX_ITER} | bs={cfg.SOLVER.IMS_PER_BATCH} | Nq={P['num_queries']} | arch={ARCH} "
              f"| seed={cfg.SEED} | budget={args.max_hours}h")
    try:
        res = trainer.train()
        if comm.is_main_process():
            with open(os.path.join(cfg.OUTPUT_DIR, "TRAINING_COMPLETE"), "w") as f:
                f.write(f"completed_iter={cfg.SOLVER.MAX_ITER}\nrun_id={RUN['run_id']}\n")
            print(f"[{RUN['run_id']}] training complete; wrote TRAINING_COMPLETE")
        return res
    except GracefulTimeLimitStop as e:
        if comm.is_main_process():
            print(f"[{RUN['run_id']}] {e} Re-run the notebook (new version) to resume.")
        return None


if __name__ == "__main__":
    parser = default_argument_parser()
    parser.add_argument("--max-hours", type=float, default=10.6)
    args = parser.parse_args()
    launch(main, args.num_gpus, num_machines=args.num_machines, machine_rank=args.machine_rank,
           dist_url=args.dist_url, args=(args,))
