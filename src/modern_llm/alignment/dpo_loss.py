"""Direct Preference Optimization loss helper.

Implements the DPO objective from Rafailov et al. (2023), Eq. 2:

    L = -log σ(β · ((log πθ(y⁺|x) - log πθ(y⁻|x))
                    - (log π_ref(y⁺|x) - log π_ref(y⁻|x))))

The reference-policy terms are what make DPO a KL-anchored objective: without
them the loss reduces to "raise log π(y⁺) and lower log π(y⁻)" with no anchor
to the SFT policy, which degenerates into unbounded log-prob boosting. The
reference terms are optional so the helper stays backwards compatible, but
`train_dpo.DPOTrainer` always supplies them from a frozen copy of the SFT
model.
"""

from __future__ import annotations

import torch
from torch import Tensor
from typing import Optional


def dpo_loss(
    chosen_logprobs: Tensor,
    rejected_logprobs: Tensor,
    beta: float = 0.1,
    reference_chosen_logprobs: Optional[Tensor] = None,
    reference_rejected_logprobs: Optional[Tensor] = None,
) -> Tensor:
    """Compute L = -log σ(β · Δ) where Δ is the DPO preference margin.

    When reference log-probs are supplied:
        Δ = (log πθ(y⁺) - log πθ(y⁻)) - (log π_ref(y⁺) - log π_ref(y⁻))
    otherwise Δ = log πθ(y⁺) - log πθ(y⁻) (legacy single-model behaviour).

    Pre:
        - chosen_logprobs and rejected_logprobs share identical shapes.
        - reference log-probs, when given, are supplied together and match the
          corresponding policy log-prob shapes.
        - beta > 0 to keep the temperature meaningful.
    Post:
        - returns a scalar suitable for `loss.backward()`.
    Complexity:
        - O(N) where N is the number of preference pairs.
    Invariants:
        - No grad flows through beta (scalar hyperparameter).
    """

    if chosen_logprobs.shape != rejected_logprobs.shape:
        raise ValueError(
            "chosen_logprobs and rejected_logprobs must have the same shape "
            f"(got {chosen_logprobs.shape} vs {rejected_logprobs.shape})"
        )
    if beta <= 0:
        raise ValueError(f"beta must be positive, received {beta}")

    policy_margin = chosen_logprobs - rejected_logprobs

    has_ref_chosen = reference_chosen_logprobs is not None
    has_ref_rejected = reference_rejected_logprobs is not None
    if has_ref_chosen != has_ref_rejected:
        raise ValueError(
            "reference_chosen_logprobs and reference_rejected_logprobs must "
            "be provided together"
        )
    if has_ref_chosen:
        assert reference_chosen_logprobs is not None
        assert reference_rejected_logprobs is not None
        if reference_chosen_logprobs.shape != chosen_logprobs.shape:
            raise ValueError(
                "reference_chosen_logprobs must match chosen_logprobs shape "
                f"(got {reference_chosen_logprobs.shape} vs {chosen_logprobs.shape})"
            )
        if reference_rejected_logprobs.shape != rejected_logprobs.shape:
            raise ValueError(
                "reference_rejected_logprobs must match rejected_logprobs shape "
                f"(got {reference_rejected_logprobs.shape} vs {rejected_logprobs.shape})"
            )
        reference_margin = reference_chosen_logprobs - reference_rejected_logprobs
        preference_margins = policy_margin - reference_margin
    else:
        preference_margins = policy_margin

    losses = -torch.nn.functional.logsigmoid(beta * preference_margins)
    return losses.mean()
