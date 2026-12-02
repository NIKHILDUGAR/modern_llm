"""YaRN context extension for ModernDecoderLM (Peng et al., 2023,
arXiv:2309.00071 — "Yet another RoPE extensioN").

Why: RoPE-trained models degrade past their trained context (attention
entropy collapse at unseen positions). The repo already ships LINEAR position
interpolation (`AttentionConfig.rope_scaling`, Chen et al. 2023), which
uniformly divides ALL frequencies and therefore (a) compresses high-frequency
local-structure angles that were trained well and (b) under-extends the
lowest frequencies. YaRN fixes both by interpolating PER FREQUENCY
("NTK-by-parts") and rescaling the attention temperature:

- NTK-by-parts: each RoPE dimension d has wavelength λ_d = 2π/inv_freq_d.
  Dimensions whose wavelength fits β_fast times inside the trained context
  (λ < L/β_fast) are left untouched; dimensions longer than the whole context
  (λ > L/β_slow) are interpolated by 1/s; the middle band gets a linear ramp
  between the two correction dimensions. s = scaling_factor = target/original.
- Attention temperature (paper §3.4.2): logits are multiplied by 1/t with
  t = 0.1·ln(s) + 1, compensating the entropy increase of longer contexts.
  For s = 1, t = 1 — exact no-op.

Implementation notes (why instance patching): `MultiHeadAttention._get_inv_freq`
REPAIRS `inv_freq` whenever it drifts from the closed-form rope_theta formula
(HF meta-load damage guard). Simply re-registering the buffer would be undone
on the next forward. We therefore patch the instance-level `_get_inv_freq`
(it is called as a bound method, so a per-instance override wins over the
class method) and clear the per-module rope factor cache. No model-code
changes are required; apply before any forward of the extended model.

GatedDeltaNet / LFM2 / NoPE layers are untouched (they carry no RoPE).
"""

from __future__ import annotations

import math
import types
from dataclasses import dataclass
from typing import List

import torch
from torch import Tensor, nn


@dataclass
class YaRNReport:
    """What apply_yarn actually changed (machine-checkable, logged by callers)."""

    scaling_factor: float
    original_max_position: int
    extended_max_position: int
    temperature: float            # t = 0.1 ln(s) + 1
    patched_attention_modules: int
    skipped_layers: int           # modules seen but not RoPE-carrying


def find_correction_dim(num_rotations: float, dim: int, base: float,
                        max_position: int) -> float:
    """RoPE dimension index whose wavelength is `num_rotations` per context.

    Inverts λ = 2π / inv_freq_d with inv_freq_d = base^(-2d/D): the dimension
    completing exactly `num_rotations` full turns over `max_position` tokens.
    (YaRN paper, Appendix B / reference implementation.)
    """
    return dim * math.log(max_position / (num_rotations * 2 * math.pi)) / (
        2 * math.log(base)
    )


def compute_yarn_inv_freq(
    head_dim: int,
    base: float,
    scaling_factor: float,
    original_max_position: int,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> Tensor:
    """NTK-by-parts interpolated inverse frequencies (YaRN, §3.4.1).

    Pre:  scaling_factor >= 1.0; head_dim even; base > 1.
    Post: (head_dim / 2,) tensor. High-frequency dims (wavelength well inside
          the trained context) are UNCHANGED; the lowest-frequency dims are
          scaled by exactly 1/scaling_factor; a linear ramp blends the middle
          band between the β_fast and β_slow correction dimensions.
    """
    if scaling_factor < 1.0:
        raise ValueError(
            f"scaling_factor must be >= 1.0 (context extension), got {scaling_factor}"
        )
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

    dims = torch.arange(0, head_dim, 2, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (dims / head_dim))

    if scaling_factor == 1.0:
        return inv_freq

    low = math.floor(
        find_correction_dim(beta_fast, head_dim, base, original_max_position)
    )
    high = math.ceil(
        find_correction_dim(beta_slow, head_dim, base, original_max_position)
    )
    low = max(low, 0)
    high = min(high, head_dim // 2 - 1)

    # Linear ramp over DIMENSION INDEX between the correction bounds: dim < low
    # -> 0 (keep), dim > high -> 1 (interpolate fully).
    ramp = torch.zeros(head_dim // 2, dtype=torch.float32)
    if high > low:
        ramp[low:high + 1] = (torch.arange(low, high + 1, dtype=torch.float32) - low) / (
            high - low
        )
        ramp[high + 1:] = 1.0
    elif low >= high:
        # Degenerate bounds (very short contexts): interpolate everything
        # beyond the clamped low bound — matches the reference implementation's
        # clamp behaviour.
        ramp[max(low, 0):] = 1.0

    return inv_freq * (1.0 - ramp * (1.0 - 1.0 / scaling_factor))


def yarn_temperature(scaling_factor: float) -> float:
    """YaRN attention temperature t = 0.1·ln(s) + 1 (paper §3.4.2). t(s=1)=1."""
    if scaling_factor <= 1.0:
        return 1.0
    return 0.1 * math.log(scaling_factor) + 1.0


def _patched_get_inv_freq(self, device: torch.device) -> Tensor:
    """Instance-level replacement for MultiHeadAttention._get_inv_freq.

    Bypasses the class repair logic (which would rebuild standard
    rope_theta frequencies and silently undo YaRN) and returns the YaRN
    frequencies instead.
    """
    return self._yarn_inv_freq.to(device)


def apply_yarn(
    model: nn.Module,
    scaling_factor: float,
    original_max_position=None,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    extend_config: bool = True,
) -> YaRNReport:
    """Apply YaRN to every RoPE-carrying MultiHeadAttention in `model`.

    Pre:  model built (rope_theta / head_dim available); call BEFORE the first
          forward of the extended-context model (rope factor caches are cleared
          here, so mid-training application also works but any cached factors
          from earlier forwards are dropped).
    Post: per-module YaRN frequencies + temperature-adjusted attention scale;
          model.config.max_seq_len extended to original*s when extend_config.

    Raises ValueError if called twice on the same module (YaRN does not
    compose: applying twice would interpolate twice).
    """
    from modern_llm.models.attention import MultiHeadAttention

    if scaling_factor < 1.0:
        raise ValueError(f"scaling_factor must be >= 1.0, got {scaling_factor}")

    cfg = getattr(model, "config", None)
    if cfg is None:
        raise ValueError("model must expose .config (ModernLLMConfig)")
    original = int(original_max_position if original_max_position is not None else cfg.max_seq_len)
    base = float(getattr(cfg, "rope_theta", 10000.0))
    temperature = yarn_temperature(scaling_factor)

    patched: List[str] = []
    skipped = 0
    for name, module in model.named_modules():
        if not isinstance(module, MultiHeadAttention):
            continue
        if not module.config.use_rope:
            skipped += 1
            continue
        if getattr(module, "_yarn_applied", False):
            raise ValueError(
                f"YaRN already applied to {name}; applying twice would "
                "interpolate frequencies twice"
            )

        yarn_inv_freq = compute_yarn_inv_freq(
            module.head_dim, base, scaling_factor, original, beta_fast, beta_slow
        )
        # Instance-level override: wins over the class repair method.
        module._yarn_inv_freq = yarn_inv_freq
        module._get_inv_freq = types.MethodType(_patched_get_inv_freq, module)  # type: ignore[method-assign]
        module._yarn_applied = True
        # YaRN attention temperature (paper §3.4.2): logits * 1/t. MultiHeadAttention
        # forwards scale=self.scale to SDPA and the manual path, so this one
        # attribute covers both code paths.
        module.scale = module.scale / temperature
        # Drop any cos/sin factors cached for the pre-YaRN frequencies.
        module._rope_factor_cache.clear()
        patched.append(name)

    if not patched:
        raise ValueError("no RoPE-carrying attention modules found; nothing to extend")

    extended = int(original * scaling_factor)
    if extend_config and extended > int(cfg.max_seq_len):
        cfg.max_seq_len = extended

    return YaRNReport(
        scaling_factor=scaling_factor,
        original_max_position=original,
        extended_max_position=extended,
        temperature=temperature,
        patched_attention_modules=len(patched),
        skipped_layers=skipped,
    )


def yarn_summary(report: YaRNReport) -> str:
    """One-line human summary for logs (structured record, agent.md convention)."""
    return (
        f"YaRN s={report.scaling_factor}: context {report.original_max_position}"
        f"->{report.extended_max_position}, temperature={report.temperature:.4f}, "
        f"patched={report.patched_attention_modules} attn modules, "
        f"skipped={report.skipped_layers} non-RoPE layers"
    )
