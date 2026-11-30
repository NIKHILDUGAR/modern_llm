"""Direct Preference Optimization loss (Rafailov et al., 2023, Eq. 2).

REVIEW FIX (maths): the previous implementation of this module computed

    L = -log σ(β · (log πθ(y⁺|x) − log πθ(y⁻|x)))

i.e. it omitted the reference-policy terms entirely and documented that
omission as a design choice. That objective is NOT DPO: without the frozen
reference anchor the optimal policy drifts to an unbounded solution
(maximize log πθ(y⁺) and/or drive log πθ(y⁻) to −∞), which is exactly the
reward-hacking degeneration the KL anchor in Eq. 2 exists to prevent. It also
coupled badly with the trainer, which computed the rejected branch under
`torch.no_grad()` from the *current* policy, so the gradient reduced to plain
unweighted SFT on chosen responses.

This module now implements the true objective from Rafailov et al. (2023):

    Δ± = log πθ(y±|x) − log πref(y±|x)
    L  = −E[ log σ( β · (Δ⁺ − Δ⁻) ) ]

with the optional label-smoothing extension used in the reference DPO
implementation (ε ∈ [0, 0.5)):

    L  = −(1−ε)·log σ(z) − ε·log σ(−z),   z = β·(Δ⁺ − Δ⁻)

For backward compatibility the reference terms remain optional: callers that
pass only (chosen, rejected, beta) get the old single-model surrogate, but the
canonical trainer (`train_dpo.DPOTrainer`) always supplies the reference
log-probs so the objective is true DPO.
"""

from __future__ import annotations

import torch
from torch import Tensor


def dpo_loss(
    chosen_logprobs: Tensor,
    rejected_logprobs: Tensor,
    beta: float = 0.1,
    chosen_ref_logprobs: Tensor | None = None,
    rejected_ref_logprobs: Tensor | None = None,
    label_smoothing: float = 0.0,
) -> Tensor:
    """Compute the DPO loss from sequence log-probs.

    Math (Rafailov et al., 2023, Eq. 2, with optional label smoothing):
        z  = β · [ (log πθ(y⁺) − log πref(y⁺)) − (log πθ(y⁻) − log πref(y⁻)) ]
        L  = −(1−ε)·log σ(z) − ε·log σ(−z)

    Pre:
        - chosen_logprobs and rejected_logprobs share identical shapes.
        - when provided, chosen_ref_logprobs / rejected_ref_logprobs match the
          corresponding policy log-prob shapes element-for-element.
        - beta > 0 to keep the temperature meaningful.
        - 0 <= label_smoothing < 0.5 (matching the reference DPO impl).
    Post:
        - returns a scalar suitable for `loss.backward()`.
    Complexity:
        - O(N) where N is the number of preference pairs.
    Invariants:
        - No grad flows through beta (scalar hyperparameter) or through the
          reference log-probs (they are detached upstream by the trainer).
    """
    if chosen_logprobs.shape != rejected_logprobs.shape:
        raise ValueError(
            "chosen_logprobs and rejected_logprobs must have the same shape "
            f"(got {chosen_logprobs.shape} vs {rejected_logprobs.shape})"
        )
    if beta <= 0:
        raise ValueError(f"beta must be positive, received {beta}")
    if not (0.0 <= label_smoothing < 0.5):
        raise ValueError(
            f"label_smoothing must be in [0, 0.5), received {label_smoothing}"
        )

    if chosen_ref_logprobs is None or rejected_ref_logprobs is None:
        # Legacy single-model surrogate kept ONLY for backward compatibility of
        # direct callers. Without reference subtraction this is not DPO (the
        # objective is unbounded and will degenerate); the canonical trainer
        # always passes reference log-probs. See module docstring.
        chosen_margins = chosen_logprobs
        rejected_margins = rejected_logprobs
    else:
        # FIX (review): true DPO — subtract the frozen reference log-probs for
        # BOTH branches so the implicit reward is anchored to the SFT policy.
        if chosen_ref_logprobs.shape != chosen_logprobs.shape:
            raise ValueError(
                "chosen_ref_logprobs must match chosen_logprobs shape "
                f"(got {chosen_ref_logprobs.shape} vs {chosen_logprobs.shape})"
            )
        if rejected_ref_logprobs.shape != rejected_logprobs.shape:
            raise ValueError(
                "rejected_ref_logprobs must match rejected_logprobs shape "
                f"(got {rejected_ref_logprobs.shape} vs {rejected_logprobs.shape})"
            )
        chosen_margins = chosen_logprobs - chosen_ref_logprobs
        rejected_margins = rejected_logprobs - rejected_ref_logprobs

    logits = beta * (chosen_margins - rejected_margins)
    if label_smoothing > 0.0:
        # Smoothed DPO (same formulation as the reference implementation):
        # a small mass ε is placed on the rejected answer, which combats
        # over-optimisation on noisy preference labels.
        losses = -(
            (1.0 - label_smoothing) * torch.nn.functional.logsigmoid(logits)
            + label_smoothing * torch.nn.functional.logsigmoid(-logits)
        )
    else:
        losses = -torch.nn.functional.logsigmoid(logits)
    return losses.mean()
