"""Refusal direction extraction and evaluation.

Adapted from https://github.com/andyrdt/refusal_direction (see LICENSE).

    from libs.refusal_direction import run_pipeline
    result, metrics = run_pipeline("meta-llama/Llama-2-7b-chat-hf", device="cuda:1",
                                   jailbreak_eval_methodologies=("substring_matching",))
    result.direction, result.layer, result.pos
"""
from .api import (
    RefusalDirection,
    evaluate_refusal_direction,
    get_refusal_direction,
    load_direction,
    load_model,
    run_pipeline,
)

__all__ = [
    "RefusalDirection",
    "evaluate_refusal_direction",
    "get_refusal_direction",
    "load_direction",
    "load_model",
    "run_pipeline",
]
