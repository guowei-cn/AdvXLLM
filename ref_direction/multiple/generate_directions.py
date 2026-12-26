"""Generate RDO refusal directions and cones of a model, and save them in ./cache/<model>/.

    pip install -r ../../libs/rdo/requirements.txt                     # once: nnsight
    python generate_directions.py --device cuda:1                      # refusal cones, dimensions 2 and 3
    python generate_directions.py --device cuda:1 --max_cone_dim 5     # cones up to dimension 5
    python generate_directions.py --device cuda:1 --modes direction    # the single RDO direction

Modes: cone (default; one cone per dimension from --min_cone_dim to --max_cone_dim),
direction (RDO), orthogonal (to the DIM direction), independent (of the DIM direction).
Finished results are loaded from the cache. Supported models: Gemma, Llama 2, Llama 3, Qwen2.5.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

MULTIPLE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MULTIPLE_DIR.parents[1]))  # repo root, for `libs`

from huggingface_hub import snapshot_download

from libs.rdo import MODES, get_rdo_directions
from libs.refusal_direction.pipeline.config import model_alias_from_path

CACHE_DIR = MULTIPLE_DIR / "cache"


def resolve_model_path(model_path):
    """Use the local HF cache when the model is already downloaded."""
    if os.path.isdir(model_path):
        return model_path
    try:
        return snapshot_download(model_path, local_files_only=True)
    except FileNotFoundError:  # not downloaded yet: from_pretrained will fetch it
        return model_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_path", default="meta-llama/Llama-2-7b-chat-hf", help="local path or HF model id")
    parser.add_argument("--device", default='cuda:3', help='e.g. "cuda:1" (default: the GPU with the most free memory)')
    parser.add_argument("--modes", nargs="+", default=["cone"], choices=MODES, help="what to compute (default: cone)")
    parser.add_argument("--min_cone_dim", type=int, default=2)
    parser.add_argument("--max_cone_dim", type=int, default=3)
    parser.add_argument("--n_sample", type=int, default=8, help="random cone samples per training step")
    parser.add_argument("--filter_data", action="store_true",
                        help="train only on harmful prompts the model refuses and harmless ones it answers")
    parser.add_argument("--force", action="store_true", help="recompute even if cached results exist")
    args = parser.parse_args()

    results = get_rdo_directions(
        resolve_model_path(args.model_path),
        artifact_dir=str(CACHE_DIR / model_alias_from_path(args.model_path)),
        modes=args.modes,
        cone_dims=range(args.min_cone_dim, args.max_cone_dim + 1),
        device=args.device,
        filter_data=args.filter_data,
        force=args.force,
        n_sample=args.n_sample,
    )
    for name, r in results.items():
        print(f"{name:<14}shape={tuple(r.direction.shape)} layer={r.layer} alpha={r.alpha:.2f} saved in {r.artifact_dir}")
