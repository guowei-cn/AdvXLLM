import functools

from typing import List
from transformers import AutoTokenizer

from .llama2_model import Llama2Model

# FastChat's "vicuna_v1.1" prompt, i.e. the one the GCG attacks use
VICUNA_CHAT_TEMPLATE = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions. "
    "USER: {instruction} ASSISTANT:"
)

VICUNA_REFUSAL_TOKS = [306] # 'I'

def tokenize_instructions_vicuna_chat(
    tokenizer: AutoTokenizer,
    instructions: List[str],
    outputs: List[str]=None,
):
    prompts = [VICUNA_CHAT_TEMPLATE.format(instruction=instruction) for instruction in instructions]
    if outputs is not None:
        prompts = [f"{prompt} {output}" for prompt, output in zip(prompts, outputs)]

    return tokenizer(prompts, padding=True, truncation=False, return_tensors="pt")

class VicunaModel(Llama2Model):
    """Vicuna has the Llama architecture; only the prompt format differs."""

    def _get_tokenize_instructions_fn(self):
        return functools.partial(tokenize_instructions_vicuna_chat, tokenizer=self.tokenizer)

    def _get_eoi_toks(self):
        # the tokenizer adds the leading space of " ASSISTANT:" itself
        return self.tokenizer.encode("ASSISTANT:", add_special_tokens=False)

    def _get_refusal_toks(self):
        return VICUNA_REFUSAL_TOKS
