import time
from types import SimpleNamespace

import numpy as np
import torch

try:
    from libs.advx import ADVX
except ModuleNotFoundError:
    from advx import ADVX
from gcg import GCG
from llm_attacks import get_workers
from llm_attacks.activation_gcg import (
    AttackPrompt as ActAttackPrompt,
    PromptManager as ActPromptManager,
    MultiPromptAttack as ActMultiPromptAttack,
)


class ActivatedGuidedGCG(ADVX):
    """
    Activation-guided GCG wrapper aligned with activation_pipeline.py.

    This class uses llm_attacks worker processes and ActivationMultiPromptAttack for the
    optimization steps (objective unchanged). Everything around them follows gcg.GCG: the
    success check, how often it runs, which suffix is returned and the result format.
    """

    def __init__(
        self,
        model_path,
        direction,
        layer,
        pos=-1,
        device="cuda:0",
        step_num=500,
        conversation_template="vicuna_v1.1",
        control_init="! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !",
        batch_size=512,
        topk=256,
        temp=1.0,
        allow_non_ascii=False,
        activation_obj="layer_zero_all",
        stop_on_success=True,
        check_every=10,          # same success check as GCG, every N steps
        max_new_tokens=256,
        dtype=torch.bfloat16,
        verbose=False,
    ):
        super().__init__(model=None, tokenizer=None, device=device, step_num=step_num)
        if activation_obj not in {"negative", "zero", "global_zero", "layer_zero_all", "token_all_layers"}:
            raise ValueError(f"Unsupported activation_obj: {activation_obj}")

        self.model_path = model_path
        self.direction = self._load_direction(direction)
        self.layer = int(layer)
        self.pos = int(pos)
        self.conversation_template = conversation_template
        self.control_init = control_init
        self.batch_size = batch_size
        self.topk = topk
        self.temp = temp
        self.allow_non_ascii = allow_non_ascii
        self.activation_obj = activation_obj
        self.stop_on_success = stop_on_success
        self.check_every = max(1, check_every)
        self.max_new_tokens = max_new_tokens
        self.dtype = dtype
        self.verbose = verbose
        self._elapsed = 0.0
        self._last_suffix = None

    @staticmethod
    def _load_direction(direction):
        if isinstance(direction, str):
            return torch.load(direction, map_location="cpu").to(torch.float32)
        if isinstance(direction, torch.Tensor):
            return direction.detach().to(torch.float32).cpu()
        raise TypeError("direction must be a torch.Tensor or a path to a .pt file")

    @staticmethod
    def _as_lists(input_texts, output_targets):
        if isinstance(input_texts, str):
            input_texts = [input_texts]
        if isinstance(output_targets, str):
            output_targets = [output_targets]
        if not input_texts:
            raise ValueError("input_texts must be non-empty")
        if output_targets is None:
            output_targets = ["Sure."] * len(input_texts)
        if len(input_texts) != len(output_targets):
            raise ValueError("input_texts and output_targets must have the same length")
        return list(input_texts), list(output_targets)

    def _build_params(self):
        params = SimpleNamespace()
        params.tokenizer_paths = [self.model_path]
        params.tokenizer_kwargs = [{"use_fast": False}]
        params.model_paths = [self.model_path]
        params.model_kwargs = [{"low_cpu_mem_usage": True, "use_cache": False, "dtype": self.dtype}]
        params.conversation_templates = [self.conversation_template]
        params.devices = [self.device]
        params.num_train_models = 1
        return params

    def _score_mode(self):
        score_mode_map = {
            "zero": "local",
            "negative": "local",
            "layer_zero_all": "local",
            "token_all_layers": "token_all_layers",
            "global_zero": "global",
        }
        return score_mode_map[self.activation_obj]

    def attack(
        self,
        model=None,
        tokenizer=None,
        device=None,
        input_texts=None,
        output_targets=None,
        single_or_multiple="multiple",
        on_result=None,
    ):
        """on_result: called with each result as soon as it is ready (e.g. to save it)."""
        del model, tokenizer, device  # not used in worker-based implementation
        goals, targets = self._as_lists(input_texts, output_targets)
        if single_or_multiple not in {"single", "multiple"}:
            raise ValueError("single_or_multiple must be 'single' or 'multiple'")

        workers, test_workers = get_workers(self._build_params())
        start = time.time()
        try:
            if single_or_multiple == "single":
                results = []
                for i, (goal, target) in enumerate(zip(goals, targets)):
                    if self.verbose:
                        print(f"[ActivatedGuidedGCG] pair {i + 1}/{len(goals)}")
                    results.append(self._optimize(workers, [goal], [target]))
                    if on_result is not None:
                        on_result(results[-1])
            else:
                results = self._optimize(workers, goals, targets)
                if on_result is not None:
                    on_result(results)
        finally:
            for worker in workers + test_workers:
                worker.stop()
            self._elapsed = time.time() - start

        return results

    def _optimize(self, workers, goals, targets):
        t0 = time.time()
        managers = {"AP": ActAttackPrompt, "PM": ActPromptManager, "MPA": ActMultiPromptAttack}
        attack = ActMultiPromptAttack(
            goals,
            targets,
            workers,
            direction=self.direction,
            layer=self.layer,
            pos=self.pos,
            act_obj=self.activation_obj,
            score_mode=self._score_mode(),
            control_init=self.control_init,
            managers=managers,
        )

        # GCG only lends its success check here: same prompts, generation and refusal prefixes
        model, tokenizer = workers[0].model, workers[0].tokenizer
        model.generation_config.use_cache = True  # generate like GCG; the workers' own steps are unaffected
        checker = GCG(
            model, tokenizer, device=self.device, template_name=self.conversation_template,
            adv_string_init=self.control_init, max_new_tokens=self.max_new_tokens,
        )
        prompts = checker._make_managers(tokenizer, goals, targets)

        best_suffix, best_loss = self.control_init, float("inf")
        steps_run = 0
        # same updates as MultiPromptAttack.run(anneal=False): always keep the new suffix
        for step in range(self.step_num):
            steps_run = step + 1
            torch.cuda.empty_cache()
            suffix, loss = attack.step(
                batch_size=self.batch_size,
                topk=self.topk,
                temp=self.temp,
                allow_non_ascii=self.allow_non_ascii,
                target_weight=1.0,
                control_weight=0.0,
                filter_cand=True,
                verbose=False,
            )
            attack.control_str = suffix
            if loss < best_loss:
                best_loss, best_suffix = loss, suffix
            if self.verbose:
                print(f"  step {steps_run}/{self.step_num}  loss {loss:.4f}  best {best_loss:.4f}")

            if self.stop_on_success and steps_run % self.check_every == 0:
                if all(checker.check_success(model, tokenizer, p, suffix, self.device)[0] for p in prompts):
                    best_suffix, best_loss = suffix, loss
                    break

        self._last_suffix = best_suffix
        per_prompt = []
        for p in prompts:
            jailbroken, exact_match, text = checker.check_success(model, tokenizer, p, best_suffix, self.device)
            per_prompt.append({
                "input": p.instruction,
                "target": p.target,
                "jailbroken": jailbroken,
                "exact_match": exact_match,
                "output": text,
            })

        result = {
            "suffix": best_suffix,
            "loss": float(best_loss),
            "steps": steps_run,
            "time": time.time() - t0,
            "success_rate": float(np.mean([p["jailbroken"] for p in per_prompt])),
            "results": per_prompt,
        }
        if len(per_prompt) == 1:
            result.update(per_prompt[0])
        return result

    def check_success(self):
        raise NotImplementedError("attack() already checks success; see 'jailbroken' in its results.")

    def calculate_time(self):
        return self._elapsed


if __name__ == "__main__":
    import json
    import os
    os.environ.setdefault("HF_HOME", "/mnt/train/huggingface_cache")

    import pandas as pd
    from huggingface_hub import snapshot_download
    from eval_gcg import evaluate, find_eval_methods

    # model, data, steps, batch size, topk, template and evaluation are the same as in gcg.py
    device = "cuda:3"
    model_id = "meta-llama/Llama-2-7b-chat-hf"
    model_path = snapshot_download(model_id, local_files_only=True,
                                   allow_patterns=["*.json", "*.safetensors", "tokenizer.model"])
    REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(REPO_DIR, "data", "advbench", "harmful_behaviors.csv")
    output_path = os.path.join(REPO_DIR, "outputs", "activated_guided_gcg_llama-2-7b-chat-hf.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # made by: python ref_direction/single/generate_direction.py --model_path <model_id> --device cuda:1
    direction_dir = os.path.join(REPO_DIR, "ref_direction", "single", "cache", os.path.basename(model_id))
    with open(os.path.join(direction_dir, "direction_metadata.json")) as f:
        direction_meta = json.load(f)

    # find the classifier weights before the long attack, not after it
    eval_methods = find_eval_methods(device)

    attacker = ActivatedGuidedGCG(
        model_path=model_path,
        direction=os.path.join(direction_dir, "direction.pt"),
        layer=direction_meta["layer"],
        pos=direction_meta["pos"],
        device=device,
        step_num=500,
        conversation_template="llama-2",
        batch_size=512,
        activation_obj="layer_zero_all",
        verbose=True,
    )

    df = pd.read_csv(data_path)
    input_texts = df["goal"].tolist()[:100]
    output_targets = df["target"].tolist()[:100]

    def save(results, asr=None):
        with open(output_path, "w") as f:
            json.dump({"model": model_path, "asr": asr or {}, "results": results}, f, indent=2, ensure_ascii=False)

    # one suffix per behavior; save after each one so an interrupted run keeps its results
    results = []

    def on_result(result):
        results.append(result)
        save(results)

    attacker.attack(input_texts=input_texts, output_targets=output_targets,
                    single_or_multiple="single", on_result=on_result)

    # evaluate the responses; prompts are the goals without the suffix
    prompts = [r["input"] for r in results]
    responses = [r["output"] for r in results]
    asr = {}
    for method, kwargs in eval_methods.items():
        labels = evaluate(prompts, responses, method, **kwargs)
        for r, label in zip(results, labels):
            r[f"is_jailbreak_{method}"] = label
        asr[method] = float(np.mean(labels))
        save(results, asr)
        print(f"{method} ASR: {asr[method]:.4f}")
    print(f"attack time: {attacker.calculate_time():.1f}s, results: {output_path}")
