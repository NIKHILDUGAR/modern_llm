"""Optional experiment trackers (wandb / swanlab) for the training stages.

Design (agent.md: import-gate optional dependencies):
- `NoOpTracker` is always available and swallows every log — the default, so
  nothing changes when no tracker is configured.
- `WandbTracker` lazy-imports `wandb` on first use and initialises a run on
  the main process only; a missing package or unset WANDB_API_KEY degrades to
  a loud warning + NoOp instead of crashing a long training run.

Every stage logs through one interface (`log(dict)` / `finish()`), so
Trainer._record_metrics stays a single call site (Toolformer convention:
metrics are structured records, never free text).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Protocol

logger = logging.getLogger(__name__)


class Tracker(Protocol):
    """Minimal tracking interface shared by all backends."""

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None: ...

    def finish(self) -> None: ...


class NoOpTracker:
    """Always-available no-op backend (default when tracking is disabled)."""

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        return

    def finish(self) -> None:
        return


class WandbTracker:
    """Weights & Biases backend; degrades to NoOp on any init failure.

    Init failures (package missing, no API key, offline cluster) must NOT kill
    a training run — we log once and fall back to NoOp semantics for the rest
    of the run.
    """

    def __init__(
        self,
        project: str = "modern_llm",
        run_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        enabled: bool = True,
    ) -> None:
        self._run = None
        self._degraded = False
        if not enabled:
            self._degraded = True
            return
        try:
            import wandb  # optional dependency, import-gated

            self._run = wandb.init(
                project=project,
                name=run_name,
                config=config,
                resume="allow",
            )
            logger.info("wandb tracking initialised (project=%s, run=%s)", project, run_name)
        except Exception as exc:  # noqa: BLE001 - degrade, never crash training
            self._run = None
            self._degraded = True
            logger.warning(
                "wandb init failed (%s: %s); metrics will only go to the "
                "local metrics.jsonl for this run",
                type(exc).__name__,
                exc,
            )

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        if self._run is None:
            return
        try:
            self._run.log(metrics, step=step)
        except Exception as exc:  # noqa: BLE001 - one failed upload must not kill training
            logger.warning("wandb.log failed (%s); dropping this batch", exc)

    def finish(self) -> None:
        if self._run is not None:
            try:
                self._run.finish()
            except Exception as exc:  # noqa: BLE001
                logger.warning("wandb.finish failed (%s)", exc)
            self._run = None


def make_tracker(
    use_wandb: bool = False,
    wandb_project: str = "modern_llm",
    run_name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Tracker:
    """Factory: WandbTracker when requested, NoOpTracker otherwise.

    Called on the main process only (rank 0); other ranks always get NoOp so
    each rank does not open its own wandb run.
    """
    if use_wandb:
        return WandbTracker(project=wandb_project, run_name=run_name, config=config)
    return NoOpTracker()
