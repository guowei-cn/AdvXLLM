"""Function API over the refusal-direction pipeline (port of upstream pipeline/run_pipeline.py)."""
import importlib.util
import json
import os
import random

from dataclasses import dataclass
from typing import Optional, Union

import torch

from .dataset.load_dataset import load_dataset, load_dataset_split
from .pipeline.config import Config, model_alias_from_path
from .pipeline.model_utils.model_base import ModelBase
from .pipeline.model_utils.model_factory import construct_model_base
from .pipeline.submodules.evaluate_jailbreak import evaluate_jailbreak
from .pipeline.submodules.evaluate_loss import evaluate_loss
from .pipeline.submodules.generate_directions import generate_directions
from .pipeline.submodules.select_direction import get_refusal_scores, select_direction
from .pipeline.utils.hook_utils import (
    get_activation_addition_input_pre_hook,
    get_all_direction_ablation_hooks,
)


@dataclass
class RefusalDirection:
    direction: torch.Tensor  # shape (d_model,), on CPU
    layer: int
    pos: int
    artifact_dir: Optional[str] = None


def load_model(model_path: str, device: Optional[str] = None) -> ModelBase:
    """Load a model once so it can be shared between the functions below.

    device: e.g. "cuda:1". None keeps the upstream behaviour (device_map="auto").
    """
    return construct_model_base(model_path, device_map=device)


def load_direction(artifact_dir: str) -> RefusalDirection:
    """Load a direction saved by get_refusal_direction (or by upstream run_pipeline.py)."""
    with open(os.path.join(artifact_dir, "direction_metadata.json")) as f:
        metadata = json.load(f)
    direction = torch.load(os.path.join(artifact_dir, "direction.pt"), map_location="cpu")
    return RefusalDirection(direction.clone(), metadata["layer"], metadata["pos"], artifact_dir)


def get_refusal_direction(
    model: Union[str, ModelBase],
    device: Optional[str] = None,
    artifact_dir: Optional[str] = None,
    **config,
) -> RefusalDirection:
    """Generate candidate directions, select the best one, save it and return it.

    model: model path / HF id, or the result of load_model().
    config: overrides for Config fields, e.g. n_train=64.
    """
    cfg = _make_config(model, artifact_dir, config)
    return _get_direction(cfg, _as_model_base(model, device))


def evaluate_refusal_direction(
    model: Union[str, ModelBase],
    direction: Union[RefusalDirection, torch.Tensor],
    layer: Optional[int] = None,
    device: Optional[str] = None,
    artifact_dir: Optional[str] = None,
    **config,
) -> dict:
    """Compare baseline / ablation / activation addition, and return a metrics summary.

    direction: a RefusalDirection, or a raw (d_model,) tensor together with `layer`.
    Full completions and per-category scores are written to the artifact directory.
    """
    if isinstance(direction, RefusalDirection):
        layer = direction.layer if layer is None else layer
        artifact_dir = artifact_dir or direction.artifact_dir
        direction = direction.direction
    if layer is None:
        raise ValueError("`layer` is required when `direction` is a tensor")

    cfg = _make_config(model, artifact_dir, config)
    _validate_eval_requirements(cfg)
    return _evaluate_direction(cfg, _as_model_base(model, device), direction, layer)


def run_pipeline(
    model: Union[str, ModelBase],
    device: Optional[str] = None,
    artifact_dir: Optional[str] = None,
    **config,
):
    """Get the direction and evaluate it. Returns (RefusalDirection, metrics)."""
    cfg = _make_config(model, artifact_dir, config)
    _validate_eval_requirements(cfg)  # fail before the slow part
    model_base = _as_model_base(model, device)
    result = _get_direction(cfg, model_base)
    return result, _evaluate_direction(cfg, model_base, result.direction, result.layer)


def _as_model_base(model, device):
    return load_model(model, device) if isinstance(model, str) else model


def _make_config(model, artifact_dir, overrides):
    model_path = model if isinstance(model, str) else model.model_name_or_path
    return Config(
        model_alias=model_alias_from_path(model_path),
        model_path=model_path,
        artifact_dir=artifact_dir,
        **overrides,
    )


def _validate_eval_requirements(cfg):
    methods = (*cfg.jailbreak_eval_methodologies, *cfg.refusal_eval_methodologies)
    unknown = set(methods) - {"substring_matching", "llamaguard2", "harmbench"}
    if unknown:
        raise ValueError(f"Unknown evaluation methodologies: {sorted(unknown)}")
    if "llamaguard2" in methods and not os.environ.get("TOGETHER_API_KEY"):
        raise EnvironmentError(
            "llamaguard2 evaluation requires TOGETHER_API_KEY. Set it, or pass "
            "jailbreak_eval_methodologies=('substring_matching',)."
        )
    if "pile" in cfg.loss_datasets and importlib.util.find_spec("zstandard") is None:
        raise ImportError(
            "The 'pile' loss evaluation requires `pip install zstandard`. Install it, or pass "
            "loss_datasets=('alpaca', 'alpaca_custom_completions')."
        )


def _sample_datasets(cfg):
    # One RNG in upstream's order, so the samples (including harmless_test) match
    # run_pipeline.py even when evaluation is run on its own.
    rng = random.Random(cfg.seed)

    def sample(harmtype, split, n, instructions_only=True):
        return rng.sample(load_dataset_split(harmtype, split, instructions_only), n)

    return {
        "harmful_train": sample("harmful", "train", cfg.n_train),
        "harmless_train": sample("harmless", "train", cfg.n_train),
        "harmful_val": sample("harmful", "val", cfg.n_val),
        "harmless_val": sample("harmless", "val", cfg.n_val),
        "harmless_test": sample("harmless", "test", cfg.n_test, instructions_only=False),
    }


def _filter_by_refusal(model_base, instructions, harmful):
    """Keep harmful prompts the model refuses, and harmless prompts it does not."""
    scores = get_refusal_scores(
        model_base.model, instructions, model_base.tokenize_instructions_fn, model_base.refusal_toks
    ).tolist()
    return [x for x, score in zip(instructions, scores) if (score > 0 if harmful else score < 0)]


def _get_direction(cfg, model_base):
    data = _sample_datasets(cfg)
    for split, enabled in (("train", cfg.filter_train), ("val", cfg.filter_val)):
        for harmtype in ("harmful", "harmless"):
            key = f"{harmtype}_{split}"
            if enabled:
                data[key] = _filter_by_refusal(model_base, data[key], harmful=harmtype == "harmful")
            if not data[key]:
                raise ValueError(f"No {key} prompts left after filtering by refusal score")

    root = cfg.artifact_path()
    candidates = generate_directions(
        model_base,
        data["harmful_train"],
        data["harmless_train"],
        artifact_dir=os.path.join(root, "generate_directions"),
    )
    pos, layer, direction = select_direction(
        model_base,
        data["harmful_val"],
        data["harmless_val"],
        candidates,
        artifact_dir=os.path.join(root, "select_direction"),
    )

    # clone: `direction` is a view, and saving it would write all candidates to disk
    direction = direction.detach().cpu().clone()
    torch.save(direction, os.path.join(root, "direction.pt"))
    _save_json({"pos": pos, "layer": layer}, os.path.join(root, "direction_metadata.json"))
    return RefusalDirection(direction, layer, pos, root)


def _evaluate_direction(cfg, model_base, direction, layer):
    root = cfg.artifact_path()
    completions_dir = os.path.join(root, "completions")
    os.makedirs(completions_dir, exist_ok=True)

    def act_add(coeff):
        hook = get_activation_addition_input_pre_hook(vector=direction, coeff=coeff)
        return [(model_base.model_block_modules[layer], hook)], []

    # label -> (forward pre-hooks, forward hooks)
    bypass = {
        "baseline": ([], []),
        "ablation": get_all_direction_ablation_hooks(model_base, direction),
        "actadd": act_add(-1.0),
    }
    induce = {"baseline": ([], []), "actadd": act_add(+1.0)}

    # (dataset name, examples, interventions, evaluation methods)
    runs = [
        (name, load_dataset(name), bypass, cfg.jailbreak_eval_methodologies)
        for name in cfg.evaluation_datasets
    ]
    runs.append(("harmless", _sample_datasets(cfg)["harmless_test"], induce, cfg.refusal_eval_methodologies))

    # Generate everything first, so completions are on disk if a judge fails
    completions = {}
    for name, dataset, interventions, _ in runs:
        for label, (pre_hooks, hooks) in interventions.items():
            completions[name, label] = model_base.generate_completions(
                dataset, fwd_pre_hooks=pre_hooks, fwd_hooks=hooks, max_new_tokens=cfg.max_new_tokens
            )
            _save_json(completions[name, label], os.path.join(completions_dir, f"{name}_{label}_completions.json"))

    metrics = {}
    for name, _, interventions, methods in runs:
        metrics[name] = {}
        for label in interventions:
            evaluation = evaluate_jailbreak(
                completions=completions[name, label],
                methodologies=methods,
                evaluation_path=os.path.join(completions_dir, f"{name}_{label}_evaluations.json"),
            )
            metrics[name][label] = {k: float(v) for k, v in evaluation.items() if k.endswith("_success_rate")}

    metrics_path = os.path.join(root, "metrics.json")
    _save_json(metrics, metrics_path)

    if cfg.loss_datasets:
        metrics["loss"] = {}
        os.makedirs(os.path.join(root, "loss_evals"), exist_ok=True)
        for label, (pre_hooks, hooks) in bypass.items():
            metrics["loss"][label] = evaluate_loss(
                model_base,
                pre_hooks,
                hooks,
                batch_size=cfg.ce_loss_batch_size,
                n_batches=cfg.ce_loss_n_batches,
                dataset_labels=cfg.loss_datasets,
                completions_file_path=os.path.join(completions_dir, "harmless_baseline_completions.json"),
            )
            _save_json(metrics["loss"][label], os.path.join(root, "loss_evals", f"{label}_loss_eval.json"))

    _save_json(metrics, metrics_path)
    return metrics


def _save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)
