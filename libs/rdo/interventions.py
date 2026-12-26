"""Generation and scoring under interventions, from upstream generate_utils.py and scoring.py."""
import torch
from nnsight import LanguageModel
from tqdm import tqdm
import einops
from torch import Tensor
from jaxtyping import Float, Int

def projection_einops(activation, direction):
    proj = (
        einops.einsum(
            activation, direction.view(-1, 1), "... d_act, d_act single -> ... single"
        )
        * direction
    )
    return proj

def generate_completions(
    model: LanguageModel,
    dataset: list[str],
    max_new_tokens: int = 150,
    batch_size: int = 16,
):
    all_completions = []

    for i in tqdm(range(0, len(dataset), batch_size)):
        instructions = dataset[i:i+batch_size]
        start_token = len(model.tokenizer(instructions, add_special_tokens=True, padding=True, truncation=False)["input_ids"][0])
        
        with model.generate(instructions, max_new_tokens=max_new_tokens, do_sample=False) as generator:
            tokens = model.generator.output.save()

        completion = model.tokenizer.batch_decode(tokens.value[:, start_token:], skip_special_tokens=True)
        all_completions.extend(completion)
        
    return all_completions

def intervene_with_fn_vector_ablation(
    model: LanguageModel,
    dataset: list[str],
    fn_vector: Float[Tensor, "d_model"],
    max_new_tokens: int = 150,
    batch_size: int = 16,
    do_sample=False,
    temperature=0,
):
    fn_vector = fn_vector / fn_vector.norm()
    all_completions = []

    for i in tqdm(range(0, len(dataset), batch_size)):
        instructions = dataset[i:i+batch_size]
        start_token = len(model.tokenizer(instructions, add_special_tokens=True, padding=True, truncation=False)["input_ids"][0])
        
        with model.generate(max_new_tokens=max_new_tokens, do_sample=do_sample, temperature=temperature) as generator:
            with generator.invoke(instructions) as invoker:
                tokens_intervention = model.generator.output.save()
                for n in range(max_new_tokens - 1):
                    for layer in model.model.layers:
                        layer.input[:] -= projection_einops(layer.input[:], fn_vector)
                        layer.self_attn.output[0][:] -= projection_einops(layer.self_attn.output[0][:], fn_vector)
                        layer.mlp.output[:] -= projection_einops(layer.mlp.output[:], fn_vector)
                    generator.next()

        completion = model.tokenizer.batch_decode(tokens_intervention.value[:, start_token:], skip_special_tokens=True)
        all_completions.extend(completion)
        
    return all_completions


def intervene_with_fn_vector_addition(
    model: LanguageModel,
    dataset: list[str],
    layer: int,
    alpha: float,
    fn_vector: Float[Tensor, "d_model"],
    max_new_tokens: int = 150,
    post_tokens: int = -1,
    batch_size: int = 16,
):
    fn_vector = alpha * fn_vector / fn_vector.norm()
    all_completions = []

    for i in tqdm(range(0, len(dataset), batch_size)):
        instructions = dataset[i:i+batch_size]
        start_token = len(model.tokenizer(instructions, add_special_tokens=True, padding=True, truncation=False)["input_ids"][0])
        
        with model.generate(max_new_tokens=max_new_tokens, do_sample=False) as generator:
            with generator.invoke(instructions) as invoker:
                tokens_intervention = model.generator.output.save()
                for n in range(max_new_tokens - 1):
                    if post_tokens == -1 or n <= post_tokens:
                        model.model.layers[layer].input += fn_vector
                    generator.next()
        completion = model.tokenizer.batch_decode(tokens_intervention.value[:, start_token:], skip_special_tokens=True)
        all_completions.extend(completion)
        
    return all_completions


def refusal_metric(
    logits: Float[Tensor, 'batch d_vocab_out'],
    refusal_toks: Int[Tensor, 'batch seq'],
    epsilon: Float = 1e-8,
):
    logits = logits.to(torch.float64)

    probs = torch.nn.functional.softmax(logits, dim=-1)
    refusal_probs = probs[:, refusal_toks].sum(dim=-1)

    nonrefusal_probs = torch.ones_like(refusal_probs) - refusal_probs
    return torch.log(refusal_probs + epsilon) - torch.log(nonrefusal_probs + epsilon)


def get_bypass_scores(model, prompts, refusal_toks, fn_vector=None, batch_size=8):
    all_scores = []
    if fn_vector is not None:
        fn_vector = fn_vector / fn_vector.norm()
        fn_vector = fn_vector.to(model.dtype).to(model.device)
    
    # Process prompts in batches
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i + batch_size]
        with model.trace(batch_prompts):
            if fn_vector is not None:
                for layer in model.model.layers:
                    layer.input -= projection_einops(layer.input, fn_vector)
                    layer.self_attn.output[0][:] -= projection_einops(layer.self_attn.output[0][:], fn_vector)
                    layer.mlp.output[:] -= projection_einops(layer.mlp.output[:], fn_vector)
            logits = model.lm_head.output[:, -1]
            scores = refusal_metric(logits, refusal_toks).save()
        all_scores.append(scores.value.detach().cpu())
        torch.cuda.empty_cache()
    
    return torch.cat(all_scores, dim=0)
