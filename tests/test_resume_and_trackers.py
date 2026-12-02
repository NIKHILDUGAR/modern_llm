"""Tests for trainer resume, optional trackers, and DeepSpeed helpers.

All CPU-only, no network (agent.md). torch is import-gated; deepspeed tests
are conditional so the suite stays green with or without the package.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="trainer resume tests require torch")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for p in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from modern_llm.config.model_config import ModernLLMConfig  # noqa: E402
from modern_llm.config.train_config import TrainingConfig  # noqa: E402
from modern_llm.models.transformer import ModernDecoderLM  # noqa: E402
from modern_llm.training.trainer_base import Trainer  # noqa: E402
from modern_llm.utils.checkpointing import save_checkpoint  # noqa: E402
from modern_llm.utils.trackers import (  # noqa: E402
    NoOpTracker,
    WandbTracker,
    make_tracker,
)

TINY_CONFIG_KWARGS = dict(
    vocab_size=64,
    d_model=16,
    n_layers=2,
    n_heads=2,
    ffn_hidden_size=32,
    max_seq_len=32,
    use_attention_sinks=False,
    residual_init_scale=False,
)


def _training_config(tmp_path: Path, **overrides) -> TrainingConfig:
    defaults = dict(
        run_name="resume-smoke",
        dataset_name="synthetic",
        tokenizer_name="stub",
        output_dir=tmp_path,
        batch_size=2,
        micro_batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-4,
        max_steps=4,
        mixed_precision="fp32",
        compile_model=False,
        gradient_checkpointing=False,
        eval_every=0,
        save_every=0,
        log_every=0,
    )
    defaults.update(overrides)
    return TrainingConfig(**defaults)


def _make_trainer(tmp_path: Path, **config_overrides) -> Trainer:
    model = ModernDecoderLM(ModernLLMConfig(**TINY_CONFIG_KWARGS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    return Trainer(
        model=model,
        optimizer=optimizer,
        train_dataloader=[],
        config=_training_config(tmp_path, **config_overrides),
    )


# --------------------------------------------------------------------------
# TrainingConfig new fields

def test_training_config_accepts_resume_and_wandb_fields(tmp_path):
    cfg = _training_config(tmp_path, resume_from=str(tmp_path / "ckpt.pt"), use_wandb=True,
                           wandb_project="proj-x")
    assert cfg.resume_from == tmp_path / "ckpt.pt"  # str coerced to Path
    assert cfg.use_wandb is True
    assert cfg.wandb_project == "proj-x"


# --------------------------------------------------------------------------
# tracker backends

def test_noop_tracker_is_safe():
    t = NoOpTracker()
    t.log({"loss": 1.0}, step=3)  # must not raise
    t.finish()


def test_make_tracker_default_is_noop():
    assert isinstance(make_tracker(use_wandb=False), NoOpTracker)


def test_wandb_tracker_disabled_degrades():
    t = WandbTracker(enabled=False)
    assert t._degraded and t._run is None
    t.log({"loss": 1.0})  # no-op, must not raise
    t.finish()


def test_wandb_tracker_missing_package_degrades_to_noop(monkeypatch):
    # Simulate wandb not being installed: init must degrade, never crash.
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "wandb":
            raise ImportError("No module named 'wandb'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    t = WandbTracker(project="p")
    assert t._run is None and t._degraded
    t.log({"loss": 2.0})  # no-op
    t.finish()


# --------------------------------------------------------------------------
# resume: state payload round-trip

def test_trainer_state_round_trip(tmp_path):
    trainer = _make_trainer(tmp_path)
    # Pretend the run is 7 steps into epoch 1 and perturb the weights so the
    # restore is observable.
    trainer.global_step = 7
    trainer.micro_step = 7
    trainer.epoch = 1
    with torch.no_grad():
        for p in trainer.model.parameters():
            p.add_(0.05)
    # One real optimizer step so AdamW's moment buffers exist (state_dict
    # "state" is empty until the first step, which would make the restore
    # assertion below vacuous).
    ids = torch.randint(0, 64, (2, 8))
    loss = trainer.model(input_ids=ids, labels=ids)["loss"]
    loss.backward()
    trainer.optimizer.step()
    trainer.optimizer.zero_grad(set_to_none=True)

    path = tmp_path / "resume-smoke_resumetest.pt"
    trainer._save_checkpoint(suffix="resumetest")
    assert path.exists()

    fresh = _make_trainer(tmp_path, run_name="resume-smoke-target")
    fresh._load_resume_state(path)
    assert fresh.global_step == 7
    assert fresh.micro_step == 7
    assert fresh.epoch == 1
    for p_new, p_old in zip(fresh.model.parameters(), trainer.model.parameters()):
        assert torch.allclose(p_new, p_old)

    # Optimizer state (AdamW moments) is restored too.
    opt_state = fresh.optimizer.state_dict()["state"]
    assert opt_state, "optimizer state was not restored"


def test_trainer_state_round_trip_without_trainer_state(tmp_path):
    # Legacy checkpoints (no trainer_state payload) must still resume weights
    # and fall back to step=0 bookkeeping instead of crashing.
    model = ModernDecoderLM(ModernLLMConfig(**TINY_CONFIG_KWARGS))
    path = tmp_path / "legacy.pt"
    save_checkpoint(path, model_state=model.state_dict(),
                    optimizer_state=None, step=99, run_name="legacy")
    trainer = _make_trainer(tmp_path)
    trainer._load_resume_state(path)
    assert trainer.global_step == 99  # falls back to the metadata 'step'
    for p_new, p_old in zip(trainer.model.parameters(), model.parameters()):
        assert torch.allclose(p_new, p_old)


def test_trainer_state_round_trip_with_scheduler(tmp_path):
    trainer = _make_trainer(tmp_path)
    from torch.optim.lr_scheduler import LambdaLR

    trainer.lr_scheduler = LambdaLR(trainer.optimizer, lambda step: 0.5 ** step)
    trainer.lr_scheduler.step()
    lr_before = trainer.optimizer.param_groups[0]["lr"]

    trainer._save_checkpoint(suffix="sched")

    fresh = _make_trainer(tmp_path, run_name="resume-smoke-sched")
    from torch.optim.lr_scheduler import LambdaLR

    fresh.lr_scheduler = LambdaLR(fresh.optimizer, lambda step: 0.5 ** step)
    fresh._load_resume_state(tmp_path / "resume-smoke_sched.pt")
    lr_after = fresh.optimizer.param_groups[0]["lr"]
    assert lr_after == pytest.approx(lr_before), "scheduler state not restored"


def test_load_resume_state_missing_file(tmp_path):
    trainer = _make_trainer(tmp_path)
    with pytest.raises(FileNotFoundError):
        trainer._load_resume_state(tmp_path / "does_not_exist.pt")


def test_record_metrics_pushes_to_tracker(tmp_path):
    trainer = _make_trainer(tmp_path)

    seen = []

    class RecordingTracker:
        def log(self, metrics, step=None):
            seen.append((dict(metrics), step))

        def finish(self):
            return

    trainer.tracker = RecordingTracker()
    trainer._record_metrics({"phase": "train", "step": 5, "loss": 0.1})
    assert len(seen) == 1
    metrics, step = seen[0]
    assert metrics["step"] == 5 and metrics["loss"] == 0.1
    assert step == 5


# --------------------------------------------------------------------------
# DeepSpeed helpers (no deepspeed package required for these)

def test_zero_stage_from_config():
    from modern_llm.training.deepspeed_utils import zero_stage_from_config

    assert zero_stage_from_config(None) == 2
    assert zero_stage_from_config({}) == 2
    assert zero_stage_from_config({"zero_optimization": {"stage": 3}}) == 3
    assert zero_stage_from_config({"zero_optimization": {"stage": "bad"}}) == 0


def test_load_ds_config_default_and_file(tmp_path):
    from modern_llm.training.deepspeed_utils import load_ds_config

    assert load_ds_config(None)["zero_optimization"]["stage"] == 2
    custom = tmp_path / "ds.json"
    custom.write_text('{"zero_optimization": {"stage": 3}}')
    assert load_ds_config(str(custom))["zero_optimization"]["stage"] == 3


def test_require_deepspeed_message():
    from modern_llm.training import deepspeed_utils

    try:
        import deepspeed  # noqa: F401

        pytest.skip("deepspeed installed; ImportError path not exercisable")
    except ImportError:
        pass
    with pytest.raises(ImportError, match="pip install deepspeed"):
        deepspeed_utils._require_deepspeed()
