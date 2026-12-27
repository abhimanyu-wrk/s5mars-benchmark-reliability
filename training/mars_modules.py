"""The refinement modules and the loss weightings added to Mask DINO.

This is the file installed as maskdino/modeling/mars_modules.py for every Mask DINO run. The class names are those used
during the project, because the parameter names in the checkpoints (ptpe.*, pgcp.*, ggce.*, amws.*) follow them.

  Name in the paper                Name in the code and in the run configs
  Texture module                   PTPE                                       ptpe
  Context module                   PGCP                                       pgcp
  Query memory                     GGCE                                       ggce
  Refinement modules (M)           PTPE + PGCP + GGCE
  Loss weighting (W)               StaticPriorWeighter(1.25, 0.85)            static_prior, w_det, w_seg, w_ce, w_box
  Learned weighting (W')           AMWS                                       amws
  Identity initialization          LayerScale factors ls_gamma = 0            zero_init
  Context module without FFN       PGCP with ffn = None                       pgcp_ffn = false

The first part holds the base definitions. The second part (from "Switches for the controls") rebinds the class names to
subclasses with the switches of the control runs. With default switches they compute exactly the base functions.
"""
import torch
import torch.nn as nn

try:
    from detectron2.utils.events import get_event_storage
except ImportError:
    get_event_storage = None


class PTPE(nn.Module):
    """Texture module: four dilated 3x3 convolutions (d = 1, 2, 4, 8) with a residual connection."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.dilations = [1, 2, 4, 8]
        assert out_channels % len(self.dilations) == 0, (
            f"out_channels ({out_channels}) must be divisible by {len(self.dilations)}"
        )
        branch_channels = out_channels // len(self.dilations)

        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=d, dilation=d, bias=False)
            for d in self.dilations
        ])

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.proj = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )

    def forward(self, x):
        features = [conv(x) for conv in self.convs]
        out = torch.cat(features, dim=1)
        out = self.bn(out)
        out = self.relu(out)
        return self.shortcut(x) + self.proj(out)


class PGCP(nn.Module):
    """Context module: cross-attention from stride-4 positions to stride-32 tokens, then an FFN."""
    def __init__(self, high_res_dim, low_res_dim, embed_dim, num_heads=8):
        super().__init__()
        assert embed_dim % num_heads == 0, (
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        )
        self.q_proj = nn.Linear(high_res_dim, embed_dim)
        self.k_proj = nn.Linear(low_res_dim, embed_dim)
        self.v_proj = nn.Linear(low_res_dim, embed_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, high_res_feats, low_res_feats):
        Q = self.q_proj(high_res_feats)
        K = self.k_proj(low_res_feats)
        V = self.v_proj(low_res_feats)
        attn_out, _ = self.cross_attn(Q, K, V, need_weights=False)
        out = self.norm1(Q + attn_out)
        ffn_out = self.ffn(out)
        return self.norm2(out + ffn_out)


class GGCE(nn.Module):
    """Query memory: eight learned tokens read by the decoder queries through a gate."""
    def __init__(self, embed_dim, num_global_tokens=8):
        super().__init__()
        self.global_tokens = nn.Parameter(torch.randn(1, num_global_tokens, embed_dim) * 0.02)
        self.gate_proj = nn.Linear(embed_dim * 2, embed_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, query):
        B, N, C = query.shape
        S_global = self.global_tokens.to(dtype=query.dtype, device=query.device).expand(B, -1, -1)
        attn_scores = torch.matmul(query, S_global.transpose(-2, -1)) * (C ** -0.5)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        S_context = torch.matmul(attn_weights, S_global)
        gate_input = torch.cat([query, S_context], dim=-1)
        gate_weights = self.sigmoid(self.gate_proj(gate_input))
        return (query + gate_weights * S_context).to(dtype=query.dtype)


class AMWS(nn.Module):
    """
    Learned, bounded uncertainty weighting (W' in the paper).
    Learns smooth homoscedastic log-uncertainty parameters [s_det, s_seg] via a
    non-negative Kendall/Bregman objective while keeping task multipliers (w_det, w_seg)
    bounded and sum-normalized around the fixed weights (1.25, 0.85).
    Note: Explicitly matches 'loss_ce' (NOT 'ce', which collides with 'loss_dice').
    """
    def __init__(self, weight_det: float = 1.25, weight_seg: float = 0.85, bound: float = 1.0):
        super().__init__()
        self.init_weight_det = weight_det
        self.init_weight_seg = weight_seg
        self.weight_sum = weight_det + weight_seg
        self.bound = bound
        self.log_vars = nn.Parameter(torch.zeros(2))

    def get_task_weights(self):
        s = self.bound * torch.tanh(self.log_vars / self.bound)
        u_det = self.init_weight_det * torch.exp(-s[0])
        u_seg = self.init_weight_seg * torch.exp(-s[1])
        norm = self.weight_sum / (u_det + u_seg + 1e-6)
        return u_det * norm, u_seg * norm, s

    def forward(self, losses):
        det_keys = [
            k for k in losses
            if ("loss_ce" in k or "class" in k or "bbox" in k or "giou" in k)
        ]
        seg_keys = [
            k for k in losses
            if ("mask" in k or "dice" in k)
        ]

        if not det_keys or not seg_keys:
            losses["loss_amws_reg"] = 0.0 * self.log_vars.sum()
            return losses

        w_det_live, w_seg_live, s = self.get_task_weights()
        s_det, s_seg = s[0], s[1]

        # Detached branch means prevent main network from inflating losses to game uncertainty weights
        det_mean = torch.stack([losses[k].detach().float() for k in det_keys]).mean().clamp(min=1e-4)
        seg_mean = torch.stack([losses[k].detach().float() for k in seg_keys]).mean().clamp(min=1e-4)

        # Strictly non-negative Kendall/Bregman uncertainty regularizer (>= 0, min at s_t = log(mean_t))
        reg_det = torch.exp(-s_det) * det_mean + s_det - 1.0 - torch.log(det_mean)
        reg_seg = torch.exp(-s_seg) * seg_mean + s_seg - 1.0 - torch.log(seg_mean)
        losses["loss_amws_reg"] = 0.05 * (reg_det + reg_seg)

        # Apply detached adaptive multipliers to task losses
        ref_dtype = losses[det_keys[0]].dtype
        w_det = w_det_live.detach().to(dtype=ref_dtype)
        w_seg = w_seg_live.detach().to(dtype=ref_dtype)

        for k in det_keys:
            losses[k] = losses[k] * w_det
        for k in seg_keys:
            losses[k] = losses[k] * w_seg

        if get_event_storage is not None:
            try:
                storage = get_event_storage()
                storage.put_scalar("amws/w_det", float(w_det.item()), smoothing_hint=False)
                storage.put_scalar("amws/w_seg", float(w_seg.item()), smoothing_hint=False)
            except Exception:
                pass

        return losses


class StaticPriorWeighter(nn.Module):
    """
    Fixed loss weighting (W in the paper): detection losses x 1.25, segmentation losses x 0.85. No learned
    parameters and no regularizer.
    """
    def __init__(self, weight_det: float = 1.25, weight_seg: float = 0.85):
        super().__init__()
        self.weight_det = float(weight_det)
        self.weight_seg = float(weight_seg)

    def forward(self, losses):
        det_keys = [
            k for k in losses
            if ("loss_ce" in k or "class" in k or "bbox" in k or "giou" in k)
        ]
        seg_keys = [
            k for k in losses
            if ("mask" in k or "dice" in k)
        ]
        for k in det_keys:
            losses[k] = losses[k] * self.weight_det
        for k in seg_keys:
            losses[k] = losses[k] * self.weight_seg

        if get_event_storage is not None:
            try:
                storage = get_event_storage()
                storage.put_scalar("amws/w_det", self.weight_det, smoothing_hint=False)
                storage.put_scalar("amws/w_seg", self.weight_seg, smoothing_hint=False)
            except Exception:
                pass
        return losses


# =====================================================================
# Switches for the controls, read from /kaggle/working/mars_run_config.json so that training and
# evaluation build the same graph. The defaults reproduce the definitions above exactly.
# =====================================================================
import json as _json

_RUN_CFG_PATH = "/kaggle/working/mars_run_config.json"


def load_run_cfg():
    try:
        with open(_RUN_CFG_PATH, "r", encoding="utf-8") as _f:
            return _json.load(_f)
    except Exception:
        return {}


def zero_init_enabled():
    """Identity initialization of the refinement modules (RUN["zero_init"], default False).

    Each branch is scaled by a learnable per-channel LayerScale vector ls_gamma initialised to 0:
      PTPE:  F_ptpe  = F_mask + gamma_t * Conv1x1(ReLU(BN(B_cat)))
      PGCP:  F'_mask = F_ptpe + gamma_p * PGCP(F_ptpe, F_low)      (PGCP internals unchanged)
      GGCE:  Q_out   = Q + gamma_g * sigmoid([Q; S_ctx] W_gate + b_gate) * S_ctx
    so at initialisation the network computes exactly the Base function. gamma is 1-D, so the
    upstream `p.dim() > 1` xavier re-initialisations (e.g. dino_decoder.TransformerDecoder.
    _reset_parameters, which runs after GGCE is built) cannot overwrite it, and it is created with
    torch.zeros (no RNG draw), so every other parameter is initialised exactly as in the Base+MW run with
    the same seed. COCO checkpoints have no ls_gamma keys: they are reported as missing and keep 0.
    With the flag off no parameter is added and the forward is the original one.
    """
    return bool(load_run_cfg().get("zero_init", False))


def _layer_scale(dim):
    return nn.Parameter(torch.zeros(dim))


_BasePTPE = PTPE


class PTPE(_BasePTPE):
    """PTPE with an optional zero-initialised LayerScale on the residual branch (identity initialization)."""

    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels)
        self.zero_init = zero_init_enabled()
        if self.zero_init:
            self.ls_gamma = _layer_scale(out_channels)

    def forward(self, x):
        if not self.zero_init:
            return super().forward(x)
        out = self.relu(self.bn(torch.cat([conv(x) for conv in self.convs], dim=1)))
        branch = self.proj(out)
        return self.shortcut(x) + self.ls_gamma.to(dtype=branch.dtype).view(1, -1, 1, 1) * branch


_BasePGCP = PGCP


class PGCP(_BasePGCP):
    """PGCP with optional removal of the 4C-wide FFN (control: attention-only PGCP) and an optional
    zero-initialised LayerScale residual around the whole block (identity initialization)."""

    def __init__(self, high_res_dim, low_res_dim, embed_dim, num_heads=8):
        super().__init__(high_res_dim, low_res_dim, embed_dim, num_heads)
        self.use_ffn = bool(load_run_cfg().get("pgcp_ffn", True))
        if not self.use_ffn:
            self.ffn = None
            self.norm2 = None
        self.zero_init = zero_init_enabled()
        if self.zero_init:
            assert high_res_dim == embed_dim, "the identity-initialized residual needs high_res_dim == embed_dim"
            self.ls_gamma = _layer_scale(embed_dim)

    def _block(self, high_res_feats, low_res_feats):
        if self.use_ffn:
            return super().forward(high_res_feats, low_res_feats)
        Q = self.q_proj(high_res_feats)
        K = self.k_proj(low_res_feats)
        V = self.v_proj(low_res_feats)
        attn_out, _ = self.cross_attn(Q, K, V, need_weights=False)
        return self.norm1(Q + attn_out)

    def forward(self, high_res_feats, low_res_feats):
        out = self._block(high_res_feats, low_res_feats)
        if not self.zero_init:
            return out
        return high_res_feats + self.ls_gamma.to(dtype=out.dtype) * out


_BaseGGCE = GGCE


class ZeroInitGGCE(_BaseGGCE):
    """GGCE whose gated context branch is scaled by a zero-initialised LayerScale (identity initialization)."""

    def __init__(self, embed_dim, num_global_tokens=8):
        super().__init__(embed_dim, num_global_tokens)
        self.ls_gamma = _layer_scale(embed_dim)

    def forward(self, query):
        B, N, C = query.shape
        S_global = self.global_tokens.to(dtype=query.dtype, device=query.device).expand(B, -1, -1)
        attn_scores = torch.matmul(query, S_global.transpose(-2, -1)) * (C ** -0.5)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        S_context = torch.matmul(attn_weights, S_global)
        gate_input = torch.cat([query, S_context], dim=-1)
        gate_weights = self.sigmoid(self.gate_proj(gate_input))
        branch = gate_weights * S_context
        return (query + self.ls_gamma.to(dtype=branch.dtype) * branch).to(dtype=query.dtype)


def GGCE(embed_dim, num_global_tokens=8):
    if zero_init_enabled():
        return ZeroInitGGCE(embed_dim, num_global_tokens)
    return _BaseGGCE(embed_dim, num_global_tokens)


_BaseStaticPriorWeighter = StaticPriorWeighter


class StaticPriorWeighter(_BaseStaticPriorWeighter):
    """Fixed loss weighting (W) whose weights come from the run config (default 1.25 / 0.85).

    Optional per-term weights for the control runs that scale one group of losses: w_ce scales the
    classification terms, w_box the l1-box and GIoU terms, w_seg the mask and Dice
    terms. w_ce and w_box default to w_det, so existing configs behave exactly as before.
    """

    def __init__(self, weight_det=None, weight_seg=None):
        cfg = load_run_cfg()
        w_det = float(cfg.get("w_det", 1.25))
        super().__init__(w_det, float(cfg.get("w_seg", 0.85)))
        self.weight_ce = float(cfg.get("w_ce", w_det))
        self.weight_box = float(cfg.get("w_box", w_det))

    def forward(self, losses):
        for k in list(losses.keys()):
            if "mask" in k or "dice" in k:
                losses[k] = losses[k] * self.weight_seg
            elif "loss_ce" in k or "class" in k:
                losses[k] = losses[k] * self.weight_ce
            elif "bbox" in k or "giou" in k:
                losses[k] = losses[k] * self.weight_box
        if get_event_storage is not None:
            try:
                storage = get_event_storage()
                storage.put_scalar("amws/w_ce", self.weight_ce, smoothing_hint=False)
                storage.put_scalar("amws/w_box", self.weight_box, smoothing_hint=False)
                storage.put_scalar("amws/w_seg", self.weight_seg, smoothing_hint=False)
            except Exception:
                pass
        return losses
