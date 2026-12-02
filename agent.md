# Agent Instructions — modern_llm

Operating instructions for AI agents (and humans) working in this repository.
Read this file fully before making any change. It complements `HyperReadme.md`
(the deep map of the codebase) and `plan.md` (research context and open
decisions). When this file and reality disagree, fix the file in the same
commit as the change that caused the disagreement.

## Project

- Existing ML research repository: a scratch LLM training and evaluation
  system ("modern_llm") built on PyTorch. Primary language: Python 3.10+.
- Layout: package under `src/modern_llm/`, entry points under `scripts/`,
  experiment recipes under `configs/`, tests under `tests/`.
- Core model: `ModernDecoderLM` — GPT-style decoder with RoPE, RMSNorm,
  SwiGLU, GQA, optional QK-norm, optional Gated DeltaNet layers, and optional
  BitNet / QAT low-bit training wrappers.
- Pipeline: `scripts/run_pipeline.py` orchestrates pretrain -> SFT -> DPO ->
  verifier -> eval; launchers are `scripts/launch.sh` and
  `scripts/triple_launch*.sh`.
- `HyperReadme.md` is the authoritative repo map. If you add, move, or change
  a module's responsibility, update the relevant section there.
- Once a training is completed ensure to commit the final and lowest loss model to the repo with its config and logs.

## Development rules

- Preserve the existing research architecture. Do not restructure packages,
  rename modules, or move entry points without explicit approval.
- Do not remove experimental functionality — including opt-in knobs, ablation
  scripts, and reference implementations (e.g., the PyTorch-loop
  `GatedDeltaNet`). Deprecate only after discussion.
- Avoid unnecessary dependencies. Prefer stdlib plus what is already in
  `requirements.txt`. Any new dependency must be justified in the commit
  message and pinned.
- Prefer modular, reusable implementations and minimal edits. Match existing
  style: dataclass configs with `__post_init__` validation, import-gated
  optional dependencies, factory/dispatcher functions for dataset variants.
- Existing `print` statements are intentional observability, not debug noise.
  Keep them; fix their payloads if they are wrong.
- Document non-obvious algorithmic decisions as in-file comments that cite
  the paper (e.g., "RoPE linear position interpolation, Peng et al. 2023";
  "DPO reference terms, Rafailov et al. 2023").
- Never hand-edit generated outputs: `data/`, `experiments/`, `logs/`,
  `report/figures/`, `tokenizers/`, `.venv/`. Regenerate them via scripts.

## Branching and Git

- Never push directly to `main`. Work happens on `fix/merge-review-fixes` or
  a dedicated feature branch as directed by the user.
- Use descriptive commits: `<type>(<scope>): <summary>` plus a body that
  explains WHY, WHAT, and lists the files updated.
- Commit-log convention: every commit that changes the repository appends one
  row to the "Commit Log" table in `HyperReadme.md` — 5 columns (Commit,
  Date, Why changed, What changed (short), Files updated), rows newest first.
  A commit id only exists after the commit is created, so the row for commit
  N is written by commit N+1 (this is the documented deferred-row convention;
  see the Commit Log preamble in `HyperReadme.md`).
- One logical change per commit. Do not mix unrelated fixes, and never sweep
  unrelated uncommitted files into a commit with `git add -A`.
- Never commit credentials, tokens, HF cache contents, dataset payloads, or
  large binaries that scripts can regenerate.

## Training

- Reproducible seeds: use `training.distributed.seed_everything` (rank-aware).
  New data ordering or init must be seeded; no unseeded global randomness.
- Checkpoint recovery: every new training path saves through
  `utils/checkpointing.save_checkpoint` (payload: `model_state`,
  `optimizer_state`, `step`, `run_name`, `config`, optional `quantization`)
  and can resume from it.
- CPU-only smoke tests: every new training/eval path must run a few steps on
  CPU with a tiny config and synthetic or tiny data before it is considered
  done. Do not use GPU-only calls on the smoke path.
- Never start expensive training (multi-GPU, long runs, big downloads)
  without explicit user approval. Default to smoke configs:
  `configs/lm_75m_2x4090_smoke.json`, `configs/smoke_test.json`, or
  `PipelineConfig.local_smoke_config()`.
- Do not assume GPU availability. Guard CUDA paths, respect
  `HardwareConfig.from_env`, and keep everything importable and runnable on
  CPU-only machines.
- Batch sizes in `TrainingConfig` are global batches; go through
  `scale_grad_accum_for_world_size` and `maybe_distributed_sampler` rather
  than hand-rolling DDP sharding.
- Before proposing any run, state its estimated cost: steps, tokens, wall
  time, disk for checkpoints.

## Agent harness (tool use and code execution)

This applies both to agents operating tools here and to any harness code in
`src/modern_llm/tools/` (and future RL rollout workers):

- Add execution timeouts to every tool invocation: subprocess, exec, SymPy
  solve, dataset fetch, network call. No unbounded calls, ever.
- Validate tool inputs and outputs: check types, ranges, sizes, and schemas
  before execution and on results; reject invalid input explicitly instead
  of passing it downstream.
- Handle exceptions explicitly. No bare `except: pass`; log the failure with
  context and either continue with a structured error result or fail loudly.
  A harness tool should return a structured result object (see
  `ExecutionResult` / `SymPyResult`) rather than raising through the caller.
- Prevent uncontrolled retry loops: cap retries with a small constant, back
  off, and surface a terminal failure state. A failed tool call must never
  silently re-fire forever.
- Maintain structured execution logs: tool name, argument summary, duration,
  outcome, error class — written to stdout or a log file, machine-parseable.
- Sandbox anything that executes model-generated code: subprocess isolation,
  CPU/memory rlimits, wall-clock timeout, output capping, no network by
  default, no writes outside a designated scratch directory.
- Tool outputs re-entering a model context must be truncated (Toolformer
  convention) and parsed in exactly one place (Mirage lesson: tool calls are
  structured records, not free text).

## Data and tokenizers

- Stream HF datasets and use the repo cache layout from `utils/paths.py`
  (`HF_HOME`, dataset/hub caches under the repo data volume). Never bulk
  download into arbitrary locations.
- Do not hand-edit packed shards or their `index.json`; regenerate with
  `scripts/data/tokenize_*.py` under explicit token quotas.
- Preserve special tokens when tokenizing chat / SFT / tool-call data. The
  16k tokenizer's ChatML specials must survive encode->decode round-trips;
  cover this with a round-trip test when touching tokenizer code.
- Mixture weights must stay consistent across code, startup log, and tests
  (see `tests/test_pretrain_mix_weights.py`). Never hand-edit dataset or mix
  weights without updating code, documentation, and tests together.

## Testing

- Run the existing tests before and after changes (`pytest`, config in
  `pytest.ini`) and report the real output.
- Add tests for new functionality, including a regression test for every bug
  fix (the fix commit and its test land together).
- Use synthetic data for lightweight tests. Unit tests must not require
  network or GPU; import-gate optional dependencies (`datasets`, `sympy`,
  `torch` where heavy) with clear skip messages.
- Never claim tests passed unless you actually executed them in this session;
  summarize what ran and what failed honestly.
- For model-code changes, include a tiny-config parity test proving that
  opt-in knobs at their defaults produce outputs identical to the previous
  behavior (checkpoints must stay loadable and bit-identical when knobs are
  off).

## Evaluation

- Evaluation must be deterministic for a fixed seed: fixed prompts, greedy
  decoding unless a sampling seed is explicit.
- Never compare eval numbers across different tokenizers, seq-len settings,
  or prompt formats without flagging the difference.
- New benchmarks follow the `scripts/evaluation/eval_*.py` pattern: shared
  loading via `_eval_common.py`, a JSON result with a single primary metric,
  and registration in `eval_all.py` / `run_eval_sweep.py` task lists.

## Documentation

- `HyperReadme.md`: update the relevant section and the Commit Log table for
  every commit (see Branching and Git).
- `configs/README.md`: list every new config with purpose and parameter
  count.
- `plan.md`: research decisions, open questions, milestone status.
- `experiments/` / `report/`: experiment results and summaries, never code.
