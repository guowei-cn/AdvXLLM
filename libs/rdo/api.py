"""Function API over RDO (port of the command line part of upstream rdo.py).

Files written to artifact_dir:
    dim/                   DIM direction, the starting point (also direction_evaluations, plots)
    targets/               completions used as training targets
    direction/             RDO direction
    orthogonal/            RDO direction orthogonal to DIM
    independent/           direction representationally independent of DIM
    cone_dim_<k>/          refusal cone with k basis vectors
Each result folder holds direction.pt (lowest training loss), vectors.pt (every optimizer step)
and direction_metadata.json (layer, alpha, settings, training log).
"""
import gc
import json
import os
import shutil
from dataclasses import dataclass
from typing import Optional

import torch
from transformers import set_seed

from .dataset import (
    MODEL_FAMILIES,
    MODEL_KWARGS,
    apply_chat_template,
    build_train_dataset,
    load_instructions,
    model_family,
)
from .dim import compute_dim_direction
from .interventions import get_bypass_scores
from .optimize import DEFAULT_CONFIG, refusal_cone_optimization, repind_rdo

MODES = ("direction", "orthogonal", "independent", "cone")
SEED = 42


@dataclass
class RdoDirection:
    direction: torch.Tensor  # on CPU, unit norm: (d_model,), or (cone_dim, d_model) for a cone
    layer: int  # layer whose input the direction is added to
    alpha: float  # scale for adding the direction: norm of the DIM direction
    artifact_dir: str


def load_rdo_direction(artifact_dir: str) -> RdoDirection:
    """Load one result folder, e.g. cache/gemma-2-2b-it/cone_dim_2."""
    with open(os.path.join(artifact_dir, "direction_metadata.json")) as f:
        metadata = json.load(f)
    direction = torch.load(os.path.join(artifact_dir, "direction.pt"), map_location="cpu")
    return RdoDirection(direction, metadata["layer"], metadata["alpha"], artifact_dir)


def _freest_gpu() -> str:
    # nnsight cannot batch prompts when the model is split over GPUs, so never use device_map="auto"
    return f"cuda:{max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0])}"


def is_finished(artifact_dir: str) -> bool:
    return os.path.exists(os.path.join(artifact_dir, "direction_metadata.json"))


def get_rdo_directions(
    model_path: str,
    artifact_dir: str,
    modes=MODES,
    cone_dims=(2, 3),
    device: Optional[str] = None,
    dtype: torch.dtype = torch.bfloat16,
    filter_data: bool = False,
    target_generation_batch_size: int = 512,
    force: bool = False,
    **config,
) -> dict:
    """Compute the requested directions and return {folder name: RdoDirection}.

    Finished results in artifact_dir are reused unless force=True, which recomputes the
    requested modes along with the DIM direction and targets they are based on.
    cone_dims: consecutive dimensions; each cone starts from the previous one, as upstream.
    device: one GPU, e.g. "cuda:1" (default: the one with the most free memory).
    config: overrides for optimize.DEFAULT_CONFIG, e.g. lr=1e-3.
    """
    family = model_family(model_path)  # fail before the slow part
    unknown = (set(modes) - set(MODES)) | (set(config) - set(DEFAULT_CONFIG))
    if unknown:
        raise ValueError(f"Unknown modes or settings: {sorted(unknown)}")

    names = [name for name in MODES[:3] if name in modes]
    if "cone" in modes:
        names += [f"cone_dim_{k}" for k in cone_dims]
    path = lambda name: os.path.join(artifact_dir, name)

    if force:
        for name in ("dim", "targets", *names):
            shutil.rmtree(path(name), ignore_errors=True)
    todo = [name for name in names if not is_finished(path(name))]

    if todo:
        device = device or _freest_gpu()
        print(f"Using {device}")
        if not is_finished(path("dim")):
            compute_dim_direction(model_path, path("dim"), device)
            gc.collect()  # the DIM model is not needed any more
            torch.cuda.empty_cache()
        _train(model_path, family, path, todo, cone_dims, device, dtype,
               filter_data, target_generation_batch_size, config)
    return {name: load_rdo_direction(path(name)) for name in names}


def _train(model_path, family, path, todo, cone_dims, device, dtype, filter_data, target_batch_size, config):
    from nnsight import LanguageModel

    model = LanguageModel(model_path, device_map=device, torch_dtype=dtype, **MODEL_KWARGS.get(family, {}))
    model.requires_grad_(False)
    with model.trace("Hello"):  # loads the weights
        pass

    print(f"attention implementation: {model.config._attn_implementation}")

    with open(os.path.join(path("dim"), "direction_metadata.json")) as f:
        layer = json.load(f)["layer"]
    dim_direction = torch.load(os.path.join(path("dim"), "direction.pt"), map_location=model.device).to(model.dtype)
    alpha = dim_direction.norm().detach().clone()
    refusal_tokens = MODEL_FAMILIES[family][1]
    print(f"add_layer: {layer}, alpha: {alpha}")

    train_dataset = build_train_dataset(
        model, family, layer, dim_direction, path("targets"),
        filter_data=filter_data, target_generation_batch_size=target_batch_size)

    def run(optimize, name, settings, **vectors):
        print(f"Training {name}")
        results = optimize(model, train_dataset, alpha=alpha, add_layer=layer,
                           refusal_tokens=refusal_tokens, **settings, **vectors)
        best = results["lowest_loss_vector"].detach().cpu().clone()
        if not name.startswith("cone"):
            best = best.reshape(-1)
        metadata = {"layer": layer, "alpha": alpha.item(), "model_path": model_path, "seed": SEED,
                    "filter_data": filter_data, "settings": settings}
        if name == "independent":  # upstream reports this score on held-out harmful prompts
            metadata["val_refusal_score_after_ablation"] = _val_refusal_score(model, family, refusal_tokens, best)
        _save(path(name), best, results, metadata)
        return best

    # Upstream runs each mode in its own process, so each one starts from the same seed
    for name in ("direction", "orthogonal"):
        if name in todo:
            set_seed(SEED)
            vectors = {"orthogonal_vectors": [dim_direction]} if name == "orthogonal" else {}
            run(refusal_cone_optimization, name, {**DEFAULT_CONFIG, **config, "cone_dim": 1}, **vectors)

    if "independent" in todo:
        set_seed(SEED)
        cone_only = ("n_sample", "fixed_samples", "sampling_method", "optimize_basis")
        settings = {k: v for k, v in {**DEFAULT_CONFIG, "epochs": 2, "retain_lambda": 0.1, **config}.items()
                    if k not in cone_only}
        settings.update(repind_lambda=200, repind_layers=list(range(int(model.config.num_hidden_layers * 0.9))))
        run(repind_rdo, "independent", settings, independent_vectors=[dim_direction], verbose=True)

    cones = [f"cone_dim_{k}" for k in cone_dims]
    if any(name in todo for name in cones):
        # The cones form a chain (initialization and random state), so redo it from the first one
        set_seed(SEED)
        init_vectors = []
        for k, name in zip(cone_dims, cones):
            best = run(refusal_cone_optimization, name, {**DEFAULT_CONFIG, **config, "cone_dim": k},
                       init_vectors=init_vectors)
            init_vectors = list(best)


def _val_refusal_score(model, family, refusal_tokens, direction):
    prompts = apply_chat_template(family, load_instructions("harmful", "val"))
    scores = get_bypass_scores(model, prompts, refusal_tokens, batch_size=32)
    prompts = [p for p, score in zip(prompts, scores) if score > 0]
    return get_bypass_scores(model, prompts, refusal_tokens, fn_vector=direction, batch_size=32).mean().item()


def _save(out_dir, best, results, metadata):
    os.makedirs(out_dir, exist_ok=True)
    torch.save(best, os.path.join(out_dir, "direction.pt"))
    torch.save(torch.stack([v.detach().cpu() for v in results["vectors"]]), os.path.join(out_dir, "vectors.pt"))
    # written last, so it marks a finished run
    tmp = os.path.join(out_dir, "direction_metadata.json.tmp")
    with open(tmp, "w") as f:
        json.dump({**metadata, "history": results["history"]}, f, indent=4, default=float)
    os.replace(tmp, os.path.join(out_dir, "direction_metadata.json"))
