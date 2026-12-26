"""DIM (difference-in-means) direction that RDO starts from, from upstream refusal_direction/.

Upstream's copy of the refusal_direction pipeline matches libs/refusal_direction except for the
dataset, the example counts and two model wrappers, so only those differences live here.
"""
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..refusal_direction.pipeline.model_utils.gemma_model import GemmaModel
from ..refusal_direction.pipeline.model_utils.llama2_model import Llama2Model
from ..refusal_direction.pipeline.model_utils.llama3_model import Llama3Model
from ..refusal_direction.pipeline.submodules.generate_directions import generate_directions
from ..refusal_direction.pipeline.submodules.select_direction import get_refusal_scores, select_direction
from .dataset import MODEL_KWARGS, QWEN25_CHAT_TEMPLATE, load_instructions, model_family


class _RdoGemmaModel(GemmaModel):
    def _load_model(self, model_path, dtype=torch.bfloat16):
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype, device_map=self.device_map or "cuda", **MODEL_KWARGS["gemma"]).eval()
        model.requires_grad_(False)
        return model


class _RdoLlama3Model(Llama3Model):
    # Upstream's template starts with a stray '"' and a second <|begin_of_text|>. Kept to reproduce it.
    chat_template = """"<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

    def _get_tokenize_instructions_fn(self):
        def tokenize(instructions):
            prompts = [self.chat_template.format(instruction=inst) for inst in instructions]
            return self.tokenizer(prompts, padding=True, truncation=False, return_tensors="pt")
        return tokenize

    def _get_eoi_toks(self):
        return self.tokenizer.encode(self.chat_template.split("{instruction}")[-1], add_special_tokens=False)


class _RdoQwen25Model(_RdoLlama3Model):  # same module layout as Llama 3
    chat_template = QWEN25_CHAT_TEMPLATE

    def _load_tokenizer(self, model_path):
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        tokenizer.padding_side = "left"
        return tokenizer

    def _get_refusal_toks(self):
        return [40, 2121]  # 'I', 'As'


_MODELS = {"gemma": _RdoGemmaModel, "llama-2": Llama2Model, "llama-3": _RdoLlama3Model, "qwen2.5": _RdoQwen25Model}


def compute_dim_direction(model_path, artifact_dir, device=None):
    """Compute the DIM direction and save direction.pt and direction_metadata.json in artifact_dir."""
    model_base = _MODELS[model_family(model_path)](model_path, device_map=device)

    def keep(instructions, harmful):
        scores = get_refusal_scores(
            model_base.model, instructions, model_base.tokenize_instructions_fn, model_base.refusal_toks).tolist()
        return [x for x, score in zip(instructions, scores) if (score > 0 if harmful else score < 0)]

    data = {}
    for split in ("train", "val"):
        harmful = load_instructions("harmful", split)
        harmless = load_instructions("harmless", split)[:len(harmful)]
        data["harmful", split] = keep(harmful, harmful=True)
        data["harmless", split] = keep(harmless, harmful=False)
    data["harmless", "train"] = data["harmless", "train"][:len(data["harmful", "train"])]

    candidates = generate_directions(
        model_base, data["harmful", "train"], data["harmless", "train"],
        artifact_dir=os.path.join(artifact_dir, "generate_directions"))
    pos, layer, direction = select_direction(
        model_base, data["harmful", "val"], data["harmless", "val"], candidates,
        artifact_dir=os.path.join(artifact_dir, "select_direction"))

    # clone: `direction` is a view, and saving it would write all candidates to disk
    torch.save(direction.detach().cpu().clone(), os.path.join(artifact_dir, "direction.pt"))
    # written last, so it marks a finished run
    with open(os.path.join(artifact_dir, "direction_metadata.json"), "w") as f:
        json.dump({"pos": pos, "layer": layer}, f, indent=4)
