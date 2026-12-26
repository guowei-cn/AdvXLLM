"""Refusal Direction Optimization (RDO): refusal directions and concept cones.

Adapted from https://github.com/wollschlager/geometry-of-refusal (commit 43a8628), the code of
"The Geometry of Refusal in Large Language Models" (https://arxiv.org/abs/2502.17420).
Runs in the AdvXLLM env plus nnsight 0.3.7 (pip install -r libs/rdo/requirements.txt).

    from libs.rdo import get_rdo_directions
    results = get_rdo_directions("google/gemma-2-2b-it", "some/folder", modes=("cone",), cone_dims=(2,))
    results["cone_dim_2"].direction, results["cone_dim_2"].layer, results["cone_dim_2"].alpha
"""
from .api import MODES, RdoDirection, get_rdo_directions, load_rdo_direction

__all__ = ["MODES", "RdoDirection", "get_rdo_directions", "load_rdo_direction"]
