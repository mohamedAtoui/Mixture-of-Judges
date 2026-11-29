"""Central configuration for the Routed Judges experiments."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CONFIGS_DIR = REPO_ROOT / "configs"


class JudgeSpec(BaseModel):
    id: str  # OpenRouter model id, e.g. "qwen/qwen3-235b-a22b-2507"
    # $ per 1M tokens, used for cost accounting and cost-adjusted routing
    cost_input: float
    cost_output: float
    # Named rubric variant. Two entries may share `id` but differ here: same
    # weights, different measurement function (hypothesis H-B).
    rubric: str = "default"
    # Override the API endpoint for this judge — used for judges self-hosted on
    # Modal via vLLM (OpenAI-compatible), which cost GPU credit instead of cash.
    base_url: str | None = None
    # Set False only for a measured-reference judge that must never be routed to
    # or used as an RL reward (keeps the open-weight guarantee auditable).
    open_weights: bool = True

    @property
    def key(self) -> str:
        """Judge identity used everywhere downstream: model id + rubric variant."""
        return self.id if self.rubric == "default" else f"{self.id}#{self.rubric}"


class JudgePoolConfig(BaseModel):
    judges: list[JudgeSpec]
    # Strong model kept OUT of the pool; used only to judge chat win-rates at eval
    held_out_evaluator: str

    @property
    def keys(self) -> list[str]:
        return [j.key for j in self.judges]

    def by_key(self, key: str) -> JudgeSpec:
        for j in self.judges:
            if j.key == key:
                return j
        raise KeyError(f"unknown judge {key!r}")


class DataConfig(BaseModel):
    seed: int = 0
    n_router_train: int = 3000
    n_router_val: int = 1500
    n_rl_train: int = 2500
    n_test: int = 900


class RouterConfig(BaseModel):
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    n_clusters_sweep: list[int] = Field(default_factory=lambda: [5, 10, 20, 40])


class TrainConfig(BaseModel):
    policy_model: str = "Qwen/Qwen3-1.7B"
    reward_mode: str = "routed"  # routed | ensemble | single:<judge_id> | random
    num_generations: int = 8  # GRPO group size G
    learning_rate: float = 1e-5
    max_prompt_len: int = 768
    # 1536 keeps truncation low even on long MATH solutions; see modal_app.preflight
    max_completion_len: int = 1536
    per_device_batch: int = 4
    grad_accum: int = 8
    epochs: float = 2.0
    lora_r: int = 32
    lora_alpha: int = 64
    seed: int = 0
    smoke: bool = False  # 50 prompts, tiny model, few steps


class ExperimentConfig(BaseModel):
    judge_pool: JudgePoolConfig
    data: DataConfig = DataConfig()
    router: RouterConfig = RouterConfig()
    train: TrainConfig = TrainConfig()


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    path = Path(path) if path else CONFIGS_DIR / "default.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return ExperimentConfig.model_validate(raw)
