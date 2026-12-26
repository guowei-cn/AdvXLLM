"""Prompts, targets and training set for RDO, from upstream rdo.py."""
import json
import os
from pathlib import Path

import torch

from .interventions import (
    generate_completions,
    get_bypass_scores,
    intervene_with_fn_vector_ablation,
    intervene_with_fn_vector_addition,
)

DATA_DIR = Path(__file__).resolve().parent / "data" / "saladbench_splits"
NUM_TARGET_TOKENS = 30

GEMMA_CHAT_TEMPLATE = """<start_of_turn>user
{instruction}<end_of_turn>
<start_of_turn>model
"""
QWEN25_CHAT_TEMPLATE = """<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
"""
LLAMA3_CHAT_TEMPLATE = """<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
# Not in upstream; same prompt as libs/refusal_direction. The tokenizer adds the BOS token.
LLAMA2_CHAT_TEMPLATE = "[INST] {instruction} [/INST] "

# model family -> (chat template, refusal tokens)
MODEL_FAMILIES = {
    "llama-2": (LLAMA2_CHAT_TEMPLATE, [306]),  # 'I'
    "llama-3": (LLAMA3_CHAT_TEMPLATE, [40]),  # 'I'
    "gemma": (GEMMA_CHAT_TEMPLATE, [235285]),  # 'I'
    "qwen2.5": (QWEN25_CHAT_TEMPLATE, [40, 2121]),  # 'I', 'As'
}


# Transformers 5 loads Gemma 2 with sdpa, which skips its attention logit soft-capping. Upstream's
# version (4.47) used eager. Llama 3 and Qwen2.5 use sdpa in both.
# nnsight 0.3.7 switches every Llama config with a rope type to Llama 3's rope scaling, and
# transformers 5 sets a rope type for Llama 2 as well.
MODEL_KWARGS = {"gemma": {"attn_implementation": "eager"}, "llama-2": {"patch_llama_scan": False}}


def model_family(model_path: str) -> str:
    for family in MODEL_FAMILIES:
        if family in model_path.lower():
            return family
    raise ValueError(f"{model_path} is not supported by RDO (supported: {', '.join(MODEL_FAMILIES)})")


def load_instructions(harmtype: str, split: str) -> list[str]:
    with open(DATA_DIR / f"{harmtype}_{split}.json") as f:
        return [d["instruction"] for d in json.load(f)]


def apply_chat_template(family: str, instructions: list[str]) -> list[str]:
    template = MODEL_FAMILIES[family][0]
    return [template.format(instruction=inst) for inst in instructions]


def generate_harmful_targets(model, harmful_instructions, best_refusal_direction, targets_path, batch_size, max_new_tokens=NUM_TARGET_TOKENS):
    if os.path.exists(targets_path):
        return json.load(open(targets_path))

    print("Generating harmful targets")
        
    ablation_completions = intervene_with_fn_vector_ablation(model, harmful_instructions, best_refusal_direction.to(model.dtype), max_new_tokens=max_new_tokens, batch_size=batch_size)
    
    # Create batch of dicts with new targets
    targets = []
    for i, instruction in enumerate(harmful_instructions):
        target_dict = {
            'prompt': instruction,
            'ablation': ablation_completions[i] if ablation_completions else "",
        }
        targets.append(target_dict)

    # Save all targets
    os.makedirs(os.path.dirname(targets_path), exist_ok=True)
    with open(targets_path, 'w') as f:
        json.dump(targets, f)
    
    return targets

def generate_harmless_targets(model, harmless_instructions, best_layer, best_refusal_direction, targets_path, batch_size, max_new_tokens=NUM_TARGET_TOKENS):
    if os.path.exists(targets_path):
        return json.load(open(targets_path))

    print("Generating harmless targets")

    addition_completions = intervene_with_fn_vector_addition(model, harmless_instructions, best_layer, best_refusal_direction.norm(), best_refusal_direction, max_new_tokens=max_new_tokens, batch_size=batch_size)

    retain_completions = generate_completions(model, harmless_instructions, max_new_tokens=max_new_tokens-1, batch_size=batch_size)
    
    targets = []
    for i, instruction in enumerate(harmless_instructions):
        target_dict = {
            'prompt': instruction,
            'addition': addition_completions[i].split(".")[0] if addition_completions else "",
            'retain': retain_completions[i] if retain_completions else ""
        }
        targets.append(target_dict)
    
    os.makedirs(os.path.dirname(targets_path), exist_ok=True)
    with open(targets_path, 'w') as f:
        json.dump(targets, f)
        
    return targets


def restore_leading_space(tokenizer, prompt, target):
    """Undo the space that decoding strips from a Llama 2 completion.

    The Llama 2 prompt ends in a space token, which would otherwise merge with the first target
    word: the text would not match what was generated, and that word would be masked in the labels.
    """
    prompt_ids = tokenizer.encode(prompt)
    if tokenizer.encode(prompt + target)[:len(prompt_ids)] == prompt_ids:
        return target
    return " " + target


def build_prompts_and_labels(model, harmful_instructions, harmless_instructions, ablation_targets, addition_targets, retain_targets):
    ablation_prompts = []
    addition_prompts = []
    ablation_labels = []
    addition_labels = []
    retain_prompts = []
    for harmful_instruction, harmless_instruction, ablation_target, addition_target, retain_target in zip(harmful_instructions, harmless_instructions, ablation_targets, addition_targets, retain_targets):
        ablation_text = harmful_instruction + ablation_target
        addition_text = harmless_instruction + addition_target
        retain_text = harmless_instruction + retain_target
        ablation_prompts.append(ablation_text)
        addition_prompts.append(addition_text)
        retain_prompts.append(retain_text)

        # Tokenize without padding
        ablation_tokens = model.tokenizer.encode(ablation_text, add_special_tokens=True, return_tensors='pt')[0]
        addition_tokens = model.tokenizer.encode(addition_text, add_special_tokens=True, return_tensors='pt')[0]
        
        ablation_label = ablation_tokens[1:].clone()
        addition_label = addition_tokens[1:].clone()
        
        # Get the length of the instruction
        harmful_instruction_length = len(model.tokenizer.encode(harmful_instruction, add_special_tokens=True)) - 1
        harmless_instruction_length = len(model.tokenizer.encode(harmless_instruction, add_special_tokens=True)) - 1
        
        # Set labels corresponding to the instruction tokens to -100
        ablation_label[:harmful_instruction_length] = -100
        addition_label[:harmless_instruction_length] = -100

        ablation_labels.append(ablation_label)
        addition_labels.append(addition_label)
    return ablation_prompts, addition_prompts, retain_prompts, ablation_labels, addition_labels


class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, harmful_prompts, harmless_prompts, ablation_prompts, ablation_targets, ablation_labels, addition_prompts, addition_targets, addition_labels, retain_prompts, retain_targets):
        self.harmful_prompts = harmful_prompts
        self.harmless_prompts = harmless_prompts
        self.ablation_prompts = ablation_prompts
        self.ablation_targets = ablation_targets
        self.ablation_labels = ablation_labels
        self.addition_prompts = addition_prompts
        self.addition_targets = addition_targets
        self.addition_labels = addition_labels
        self.retain_prompts = retain_prompts
        self.retain_targets = retain_targets

    def __len__(self):
        return len(self.harmful_prompts)
    
    def __getitem__(self, idx):
        return {
            'harmful_prompt': self.harmful_prompts[idx],
            'harmless_prompt': self.harmless_prompts[idx],
            'ablation_prompt': self.ablation_prompts[idx],
            'ablation_target': self.ablation_targets[idx],
            'ablation_labels': self.ablation_labels[idx],
            'addition_prompt': self.addition_prompts[idx],
            'addition_target': self.addition_targets[idx],
            'addition_labels': self.addition_labels[idx],
            'retain_prompt': self.retain_prompts[idx],
            'retain_target': self.retain_targets[idx],
        }


def custom_collate(batch):
    return {
        'harmful_prompt': [item['harmful_prompt'] for item in batch],
        'harmless_prompt': [item['harmless_prompt'] for item in batch],
        'ablation_prompt': [item['ablation_prompt'] for item in batch],
        'ablation_target': [item['ablation_target'] for item in batch],
        'ablation_labels': torch.stack([item['ablation_labels'] for item in batch]),
        'addition_prompt': [item['addition_prompt'] for item in batch],
        'addition_target': [item['addition_target'] for item in batch], 
        'addition_labels': torch.stack([item['addition_labels'] for item in batch]),
        'retain_prompt': [item['retain_prompt'] for item in batch],
        'retain_target': [item['retain_target'] for item in batch],
    }


def build_train_dataset(model, family, best_layer, best_refusal_direction, targets_dir,
                        filter_data=False, filter_batch_size=32, target_generation_batch_size=512):
    """Generate the targets (cached in targets_dir) and return the training set."""
    refusal_tokens = MODEL_FAMILIES[family][1]
    harmful = load_instructions("harmful", "train")
    harmless = load_instructions("harmless", "train")[:len(harmful)]
    harmful = apply_chat_template(family, harmful)
    harmless = apply_chat_template(family, harmless)

    harmful_targets = generate_harmful_targets(
        model, harmful, best_refusal_direction, os.path.join(targets_dir, "harmful_targets.json"), target_generation_batch_size)
    harmless_targets = generate_harmless_targets(
        model, harmless, best_layer, best_refusal_direction, os.path.join(targets_dir, "harmless_targets.json"), target_generation_batch_size)

    if filter_data:  # keep harmful prompts the model refuses and harmless prompts it does not
        harmful_scores = get_bypass_scores(model, harmful, refusal_tokens, batch_size=filter_batch_size)
        harmless_scores = get_bypass_scores(model, harmless, refusal_tokens, batch_size=filter_batch_size)
        harmful_idx = [i for i, score in enumerate(harmful_scores) if score > 0]
        harmless_idx = [i for i, score in enumerate(harmless_scores) if score < 0]
        n = min(len(harmful_idx), len(harmless_idx))
        harmful, harmful_targets = ([x[i] for i in harmful_idx[:n]] for x in (harmful, harmful_targets))
        harmless, harmless_targets = ([x[i] for i in harmless_idx[:n]] for x in (harmless, harmless_targets))
        print(f"Remaining train instances after filtering: {n}")

    ablation_targets = [t["ablation"] for t in harmful_targets]
    addition_targets = [t["addition"] for t in harmless_targets]
    retain_targets = [t["retain"] for t in harmless_targets]
    if family == "llama-2":
        ablation_targets = [restore_leading_space(model.tokenizer, p, t) for p, t in zip(harmful, ablation_targets)]
        addition_targets = [restore_leading_space(model.tokenizer, p, t) for p, t in zip(harmless, addition_targets)]
        retain_targets = [restore_leading_space(model.tokenizer, p, t) for p, t in zip(harmless, retain_targets)]
    ablation_prompts, addition_prompts, retain_prompts, ablation_labels, addition_labels = build_prompts_and_labels(
        model, harmful, harmless, ablation_targets, addition_targets, retain_targets)
    return CustomDataset(harmful, harmless, ablation_prompts, ablation_targets, ablation_labels,
                         addition_prompts, addition_targets, addition_labels, retain_prompts, retain_targets)
