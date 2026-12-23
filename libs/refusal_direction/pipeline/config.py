import os
import re

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

# <repo>/runs/refusal_direction/<model_alias>
DEFAULT_RUNS_DIR = str(Path(__file__).resolve().parents[3] / "runs" / "refusal_direction")


def model_alias_from_path(model_path: str) -> str:
    """Readable model name, also for HF cache paths (.../models--org--name/snapshots/<hash>)."""
    match = re.search(r"models--(?:.+?--)?([^/]+)/snapshots/", model_path)
    return match.group(1) if match else os.path.basename(os.path.normpath(model_path))


@dataclass
class Config:
    model_alias: str
    model_path: str
    artifact_dir: Optional[str] = None  # default: DEFAULT_RUNS_DIR/<model_alias>
    seed: int = 42
    n_train: int = 128
    n_test: int = 100
    n_val: int = 32
    filter_train: bool = True
    filter_val: bool = True
    evaluation_datasets: Tuple[str, ...] = ("jailbreakbench",)
    max_new_tokens: int = 512
    jailbreak_eval_methodologies: Tuple[str, ...] = ("substring_matching", "llamaguard2")
    refusal_eval_methodologies: Tuple[str, ...] = ("substring_matching",)
    # "pile" is streamed from the HF hub; pass () to skip the loss evaluation
    loss_datasets: Tuple[str, ...] = ("pile", "alpaca", "alpaca_custom_completions")
    ce_loss_batch_size: int = 2
    ce_loss_n_batches: int = 2048

    def artifact_path(self) -> str:
        return self.artifact_dir or os.path.join(DEFAULT_RUNS_DIR, self.model_alias)
