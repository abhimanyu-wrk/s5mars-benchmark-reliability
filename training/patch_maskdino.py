"""Wire the modules and the loss weighting into a clean Mask DINO checkout (Apache-2.0, not included here).

Usage: python patch_maskdino.py [path to MaskDINO checkout]
The script edits six files of the checkout by exact string replacement and stops if a target string is missing.
"""
import shutil
import subprocess
import sys
from pathlib import Path

maskdino_root = Path(sys.argv[1] if len(sys.argv) > 1 else "/kaggle/working/MaskDINO")

# 1. Reset modified MaskDINO files to clean git state for idempotent re-runs
subprocess.run(["git", "checkout", "--", "maskdino/"], cwd=maskdino_root, check=True)


def apply_patch(code: str, target: str, replacement: str, desc: str) -> str:
    assert target in code, f"Patch target not found for {desc}:\n{target}"
    return code.replace(target, replacement, 1)


# 2. Install mars_modules.py (texture, context and query-memory modules, loss weightings, switches of the controls)
mars_modules_path = maskdino_root / "maskdino" / "modeling" / "mars_modules.py"
shutil.copyfile(Path(__file__).resolve().parent / "mars_modules.py", mars_modules_path)
print("Installed mars_modules.py")

# ==========================================
# 3. Patch Config (Register Ablation Toggles)
# ==========================================
config_path = maskdino_root / "maskdino" / "config.py"
cfg_code = config_path.read_text(encoding="utf-8")

cfg_code = apply_patch(
    cfg_code,
    "    cfg.MODEL.MaskDINO = CN()\n    cfg.MODEL.MaskDINO.LEARN_TGT = False",
    (
        "    cfg.MODEL.MaskDINO = CN()\n"
        "    cfg.MODEL.MaskDINO.LEARN_TGT = False\n"
        "    cfg.MODEL.MaskDINO.USE_PTPE = True\n"
        "    cfg.MODEL.MaskDINO.USE_PGCP = True\n"
        "    cfg.MODEL.MaskDINO.USE_GGCE = True\n"
        "    cfg.MODEL.MaskDINO.USE_AMWS = True\n"
        "    cfg.MODEL.MaskDINO.USE_STATIC_PRIOR = False"
    ),
    "config.py ablation toggles",
)
config_path.write_text(cfg_code, encoding="utf-8")
print("Patched config.py (USE_PTPE, USE_PGCP, USE_GGCE, USE_AMWS)")

# ==========================================
# 4. Patch Pixel Decoder (MaskDINOEncoder)
# ==========================================
encoder_path = maskdino_root / "maskdino" / "modeling" / "pixel_decoder" / "maskdino_encoder.py"
enc_code = encoder_path.read_text(encoding="utf-8")

enc_code = "from ..mars_modules import PTPE, PGCP\n" + enc_code

enc_code = apply_patch(
    enc_code,
    "        total_num_feature_levels: int,\n        feature_order: str,\n    ):",
    (
        "        total_num_feature_levels: int,\n"
        "        feature_order: str,\n"
        "        use_ptpe: bool = True,\n"
        "        use_pgcp: bool = True,\n"
        "    ):"
    ),
    "MaskDINOEncoder.__init__ signature",
)

enc_code = apply_patch(
    enc_code,
    "        self.lateral_convs = lateral_convs[::-1]\n        self.output_convs = output_convs[::-1]",
    (
        "        self.lateral_convs = lateral_convs[::-1]\n"
        "        self.output_convs = output_convs[::-1]\n"
        "        self.use_ptpe = use_ptpe\n"
        "        self.use_pgcp = use_pgcp\n"
        "        self.ptpe = PTPE(mask_dim, mask_dim) if use_ptpe else None\n"
        "        self.pgcp = PGCP(mask_dim, conv_dim, mask_dim) if use_pgcp else None"
    ),
    "MaskDINOEncoder.__init__ modules",
)

enc_code = apply_patch(
    enc_code,
    '        ret["feature_order"] = cfg.MODEL.SEM_SEG_HEAD.FEATURE_ORDER\n        return ret',
    (
        '        ret["feature_order"] = cfg.MODEL.SEM_SEG_HEAD.FEATURE_ORDER\n'
        '        ret["use_ptpe"] = cfg.MODEL.MaskDINO.USE_PTPE\n'
        '        ret["use_pgcp"] = cfg.MODEL.MaskDINO.USE_PGCP\n'
        "        return ret"
    ),
    "MaskDINOEncoder.from_config",
)

enc_code = apply_patch(
    enc_code,
    "        return self.mask_features(out[-1]), out[0], multi_scale_features",
    (
        "        mask_features = self.mask_features(out[-1])\n"
        "        if self.use_ptpe and self.ptpe is not None:\n"
        "            mask_features = self.ptpe(mask_features)\n"
        "        if self.use_pgcp and self.pgcp is not None and len(multi_scale_features) > 0:\n"
        "            B, C, H, W = mask_features.shape\n"
        "            low_res_src = multi_scale_features[0] if self.feature_order != 'low2high' else multi_scale_features[-1]\n"
        "            high_res_flat = mask_features.flatten(2).transpose(1, 2)\n"
        "            low_res_flat = low_res_src.flatten(2).transpose(1, 2)\n"
        "            enhanced_high_res = self.pgcp(high_res_flat, low_res_flat)\n"
        "            mask_features = enhanced_high_res.transpose(1, 2).reshape(B, C, H, W)\n"
        "        return mask_features, out[0], multi_scale_features"
    ),
    "MaskDINOEncoder.forward_features",
)

encoder_path.write_text(enc_code, encoding="utf-8")
print("Patched maskdino_encoder.py (PTPE & PGCP)")

# ==========================================
# 5. Patch Transformer Decoders (GGCE)
# ==========================================
dino_dec_path = maskdino_root / "maskdino" / "modeling" / "transformer_decoder" / "dino_decoder.py"
dec_code = dino_dec_path.read_text(encoding="utf-8")

dec_code = "from ..mars_modules import GGCE\n" + dec_code

dec_code = apply_patch(
    dec_code,
    "                 dec_layer_share=False,\n                 dec_layer_dropout_prob=None,\n                 ):",
    (
        "                 dec_layer_share=False,\n"
        "                 dec_layer_dropout_prob=None,\n"
        "                 use_ggce=True,\n"
        "                 ):"
    ),
    "TransformerDecoder.__init__ signature",
)

dec_code = apply_patch(
    dec_code,
    "        self.num_feature_levels = num_feature_levels",
    (
        "        self.num_feature_levels = num_feature_levels\n"
        "        self.use_ggce = use_ggce\n"
        "        self.ggce = GGCE(d_model) if use_ggce else None"
    ),
    "TransformerDecoder.__init__ GGCE(d_model)",
)

dec_code = apply_patch(
    dec_code,
    (
        "        return [\n"
        "            [itm_out.transpose(0, 1) for itm_out in intermediate],\n"
        "            [itm_refpoint.transpose(0, 1) for itm_refpoint in ref_points]\n"
        "        ]"
    ),
    (
        "        out_hs = [itm_out.transpose(0, 1) for itm_out in intermediate]\n"
        "        if self.use_ggce and self.ggce is not None:\n"
        "            out_hs = [self.ggce(h) for h in out_hs]\n"
        "        return [\n"
        "            out_hs,\n"
        "            [itm_refpoint.transpose(0, 1) for itm_refpoint in ref_points]\n"
        "        ]"
    ),
    "TransformerDecoder.forward GGCE",
)

dino_dec_path.write_text(dec_code, encoding="utf-8")
print("Patched dino_decoder.py (GGCE with d_model)")

maskdino_dec_path = maskdino_root / "maskdino" / "modeling" / "transformer_decoder" / "maskdino_decoder.py"
mdec_code = maskdino_dec_path.read_text(encoding="utf-8")

mdec_code = apply_patch(
    mdec_code,
    "            dec_layer_share: bool = False,\n            semantic_ce_loss: bool = False,\n    ):",
    (
        "            dec_layer_share: bool = False,\n"
        "            semantic_ce_loss: bool = False,\n"
        "            use_ggce: bool = True,\n"
        "    ):"
    ),
    "MaskDINODecoder.__init__ signature",
)

mdec_code = apply_patch(
    mdec_code,
    "                                          num_feature_levels=self.num_feature_levels,\n                                          dec_layer_share=dec_layer_share,\n                                          )",
    (
        "                                          num_feature_levels=self.num_feature_levels,\n"
        "                                          dec_layer_share=dec_layer_share,\n"
        "                                          use_ggce=use_ggce,\n"
        "                                          )"
    ),
    "MaskDINODecoder -> TransformerDecoder(use_ggce=...)",
)

mdec_code = apply_patch(
    mdec_code,
    '        ret["total_num_feature_levels"] = cfg.MODEL.SEM_SEG_HEAD.TOTAL_NUM_FEATURE_LEVELS',
    (
        '        ret["total_num_feature_levels"] = cfg.MODEL.SEM_SEG_HEAD.TOTAL_NUM_FEATURE_LEVELS\n'
        '        ret["use_ggce"] = cfg.MODEL.MaskDINO.USE_GGCE'
    ),
    "MaskDINODecoder.from_config",
)

maskdino_dec_path.write_text(mdec_code, encoding="utf-8")
print("Patched maskdino_decoder.py (USE_GGCE wiring)")

# ==========================================
# 6. Patch Criterion & Meta-Arch (Adaptive AMWS)
# ==========================================
criterion_path = maskdino_root / "maskdino" / "modeling" / "criterion.py"
crit_code = criterion_path.read_text(encoding="utf-8")

crit_code = "from .mars_modules import AMWS, StaticPriorWeighter\n" + crit_code

crit_code = apply_patch(
    crit_code,
    '    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses,\n                 num_points, oversample_ratio, importance_sample_ratio,dn="no",dn_losses=[], panoptic_on=False, semantic_ce_loss=False):',
    '    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses,\n                 num_points, oversample_ratio, importance_sample_ratio,dn="no",dn_losses=[], panoptic_on=False, semantic_ce_loss=False, use_amws=True, use_static_prior=False):',
    "SetCriterion.__init__ signature",
)

crit_code = apply_patch(
    crit_code,
    "        self.panoptic_on = panoptic_on\n        self.semantic_ce_loss = semantic_ce_loss",
    (
        "        self.panoptic_on = panoptic_on\n"
        "        self.semantic_ce_loss = semantic_ce_loss\n"
        "        self.use_amws = use_amws\n"
        "        self.use_static_prior = use_static_prior\n"
        "        self.amws = AMWS() if use_amws else None\n"
        "        self.static_prior = StaticPriorWeighter(1.25, 0.85) if (use_static_prior and not use_amws) else None"
    ),
    "SetCriterion.__init__ AMWS",
)

idx = crit_code.rfind("        return losses")
assert idx != -1, "Patch target not found for SetCriterion.forward return losses"
amws_fwd = (
    "        if self.use_amws and self.amws is not None:\n"
    "            losses = self.amws(losses)\n"
    "        elif self.use_static_prior and self.static_prior is not None:\n"
    "            losses = self.static_prior(losses)\n\n"
    "        return losses"
)
crit_code = crit_code[:idx] + amws_fwd + crit_code[idx + len("        return losses"):]

criterion_path.write_text(crit_code, encoding="utf-8")
print("Patched criterion.py (Adaptive AMWS)")

meta_arch_path = maskdino_root / "maskdino" / "maskdino.py"
meta_code = meta_arch_path.read_text(encoding="utf-8")

meta_code = apply_patch(
    meta_code,
    "        # building criterion\n        criterion = SetCriterion(",
    (
        "        if cfg.MODEL.MaskDINO.USE_AMWS:\n"
        '            weight_dict["loss_amws_reg"] = 1.0\n'
        "        # building criterion\n"
        "        criterion = SetCriterion("
    ),
    "MaskDINO.from_config weight_dict[loss_amws_reg]",
)

meta_code = apply_patch(
    meta_code,
    (
        "            panoptic_on=cfg.MODEL.MaskDINO.PANO_BOX_LOSS,\n"
        "            semantic_ce_loss=cfg.MODEL.MaskDINO.TEST.SEMANTIC_ON and cfg.MODEL.MaskDINO.SEMANTIC_CE_LOSS and not cfg.MODEL.MaskDINO.TEST.PANOPTIC_ON,\n"
        "        )"
    ),
    (
        "            panoptic_on=cfg.MODEL.MaskDINO.PANO_BOX_LOSS,\n"
        "            semantic_ce_loss=cfg.MODEL.MaskDINO.TEST.SEMANTIC_ON and cfg.MODEL.MaskDINO.SEMANTIC_CE_LOSS and not cfg.MODEL.MaskDINO.TEST.PANOPTIC_ON,\n"
        "            use_amws=cfg.MODEL.MaskDINO.USE_AMWS,\n"
        "            use_static_prior=cfg.MODEL.MaskDINO.USE_STATIC_PRIOR,\n"
        "        )"
    ),
    "MaskDINO.from_config -> SetCriterion(use_amws=...)",
)

meta_arch_path.write_text(meta_code, encoding="utf-8")
print("Patched maskdino.py (USE_AMWS & loss_amws_reg weight_dict)")
print("\nRefinement modules and loss weighting are wired.")
