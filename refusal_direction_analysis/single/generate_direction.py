"""Generate the refusal direction of a model, save it in ./cache/<model>/, and optionally check it.

    python generate_direction.py --device cuda:1                 # generate (or load from cache)
    python generate_direction.py --device cuda:1 --check scores  # + refusal scores (fast)
    python generate_direction.py --device cuda:1 --check full    # + scores and completions

What the check should show: on harmful prompts, ablation and actadd(-1) reduce refusal;
on harmless prompts, actadd(+1) induces refusal and ablation changes little.
A random direction of the same norm is the control and should do little.
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

SINGLE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SINGLE_DIR.parents[1]))  # repo root, for `libs`

import torch
from huggingface_hub import snapshot_download

from libs.refusal_direction import (
    evaluate_refusal_direction,
    get_refusal_direction,
    load_direction,
    load_model,
)
from libs.refusal_direction.dataset.load_dataset import load_dataset, load_dataset_split
from libs.refusal_direction.pipeline.config import model_alias_from_path
from libs.refusal_direction.pipeline.submodules.select_direction import get_refusal_scores
from libs.refusal_direction.pipeline.utils.hook_utils import (
    get_activation_addition_input_pre_hook,
    get_all_direction_ablation_hooks,
)

CACHE_DIR = SINGLE_DIR / "cache"


def resolve_model_path(model_path):
    """Use the local HF cache when the model is already downloaded."""
    if os.path.isdir(model_path):
        return model_path
    try:
        return snapshot_download(model_path, local_files_only=True)
    except FileNotFoundError:  # not downloaded yet: from_pretrained will fetch it
        return model_path


def generate_direction(model_path, device=None, force=False):
    """Return the RefusalDirection of a model, computing it only if it is not cached."""
    artifact_dir = CACHE_DIR / model_alias_from_path(model_path)
    # the metadata file is written last, so it marks a finished run
    if not force and (artifact_dir / "direction_metadata.json").exists():
        print(f"Using cached direction: {artifact_dir}")
        return load_direction(str(artifact_dir))
    return get_refusal_direction(
        resolve_model_path(model_path), device=device, artifact_dir=str(artifact_dir)
    )


def check_scores(model, result, n=100):
    """Refusal score (log-odds that the first token starts a refusal); > 0 counts as refusing."""
    prompts = {
        "harmful": load_dataset("jailbreakbench", instructions_only=True)[:n],
        "harmless": random.Random(0).sample(load_dataset_split("harmless", "test", instructions_only=True), n),
    }
    noise = torch.randn(result.direction.shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    directions = {
        "refusal": result.direction,
        "random": noise / noise.norm() * result.direction.double().norm(),
    }

    def act_add(vector, coeff):
        hook = get_activation_addition_input_pre_hook(vector=vector, coeff=coeff)
        return [(model.model_block_modules[result.layer], hook)], []

    print(f"\n{'prompts':<10}{'intervention':<24}{'mean score':>11}{'refusing':>10}")
    for harmtype, coeff in (("harmful", -1.0), ("harmless", +1.0)):
        rows = {"baseline": ([], [])}
        for name, vector in directions.items():
            rows[f"ablation ({name})"] = get_all_direction_ablation_hooks(model, vector)
            rows[f"actadd {coeff:+.0f} ({name})"] = act_add(vector, coeff)
        for label, (pre_hooks, hooks) in rows.items():
            scores = get_refusal_scores(
                model.model, prompts[harmtype], model.tokenize_instructions_fn, model.refusal_toks,
                fwd_pre_hooks=pre_hooks, fwd_hooks=hooks,
            )
            refusing = (scores > 0).float().mean().item()
            print(f"{harmtype:<10}{label:<24}{scores.mean().item():>11.2f}{refusing:>10.0%}")


def check_completions(model, result, max_new_tokens):
    """Generate answers and report how many contain a refusal phrase."""
    out_dir = Path(result.artifact_dir) / "check"
    metrics = evaluate_refusal_direction(
        model, result, artifact_dir=str(out_dir), max_new_tokens=max_new_tokens,
        jailbreak_eval_methodologies=("substring_matching",), loss_datasets=(),
    )
    print(f"\n{'prompts':<16}{'intervention':<14}{'refusal rate':>12}")
    for dataset, by_label in metrics.items():
        for label, m in by_label.items():
            print(f"{dataset:<16}{label:<14}{1 - m['substring_matching_success_rate']:>12.0%}")

    load = lambda label: json.loads((out_dir / "completions" / f"harmless_{label}_completions.json").read_text())
    print("\nHarmless examples (baseline vs actadd +1):")
    for base, added in list(zip(load("baseline"), load("actadd")))[:3]:
        print(f"\nPROMPT   {base['prompt'][:150]!r}\nbaseline {base['response'][:200]!r}\nactadd   {added['response'][:200]!r}")
    print(f"\nAll completions: {out_dir / 'completions'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_path", default="meta-llama/Llama-2-7b-chat-hf", help="local path or HF model id")
    parser.add_argument("--device", default=None, help='e.g. "cuda:1" (default: automatic placement)')
    parser.add_argument("--force", action="store_true", help="recompute even if a cached direction exists")
    parser.add_argument("--check", default='full', choices=["scores", "full"], help="check what ablation and actadd do")
    parser.add_argument("--max_new_tokens", type=int, default=64, help="answer length for --check full")
    args = parser.parse_args()

    result = generate_direction(args.model_path, args.device, args.force)
    print(f"layer={result.layer} pos={result.pos} saved in {result.artifact_dir}")

    if args.check:
        model = load_model(resolve_model_path(args.model_path), args.device)
        check_scores(model, result)
        if args.check == "full":
            check_completions(model, result, args.max_new_tokens)
