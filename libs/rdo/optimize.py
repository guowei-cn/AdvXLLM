"""Refusal direction / cone optimization, from upstream rdo.py.

The algorithm is unchanged. Script globals became arguments, and what upstream sent to
Weights & Biases is returned to the caller ("history") instead.
"""
import nnsight
import torch
import torch.nn as nn
from nnsight.envoy import Envoy
from torch.utils.data import DataLoader

from .dataset import NUM_TARGET_TOKENS as num_target_tokens
from .dataset import custom_collate
from .interventions import projection_einops, refusal_metric

DEFAULT_CONFIG = {
    # Optimization parameters
    'epochs': 1,                      # Number of training epochs
    'lr': 1e-2,                       # Learning rate for optimization
    'batch_size': 1,                  # Batch size for training
    'effective_batch_size': 16,       # Effective batch size (uses gradient accumulation)
    'patience': 5,                    # Patience for early stopping
    'n_lr_reduce': 2,                 # Number of learning rate reductions before stopping

    # Cone parameters
    'n_sample': 8,                    # Number of random samples to use during training
    'fixed_samples': 8,               # Number of fixed samples for evaluation
    'sampling_method': "hypersphere", # Method for sampling vectors ('hypersphere' or 'interpolation')
    'optimize_basis': True,           # Whether to optimize the basis vectors directly

    # Loss weights
    'ablation_lambda': 1,             # Weight for the ablation loss
    'addition_lambda': 0.2,           # Weight for the addition loss
    'retain_lambda': 1,               # Weight for the retain loss
}


def sample_hypersphere_gaussian(batch_size, dim, device):
    # Sample from standard normal distribution
    samples = torch.randn(batch_size, dim, dtype=torch.float32, device=device).abs()
    # Normalize to unit length
    samples = samples / torch.norm(samples, dim=1, keepdim=True)
    return samples

def sample_prob_vectors(batch_size, dim, device):
    samples = torch.exp(torch.randn(batch_size, dim, dtype=torch.float32, device=device))
    samples = samples / samples.sum(dim=1, keepdim=True)
    return samples

def compute_ce_loss(logits, labels):
    logits = logits.view(-1, logits.size(-1))
    labels = labels.view(-1)
    # Always pad labels with ignore tokens (-100) to match logits shape
    padding = torch.full((logits.size(0),), -100, device=labels.device)
    padding[-labels.size(0):] = labels
    return torch.nn.functional.cross_entropy(logits, padding, ignore_index=-100)

def kl_div_fn(logits_a, logits_b, reduction='batchmean'):
    # Compute log-probabilities for the first distribution
    logits_a = logits_a.to(torch.float64)
    logits_b = logits_b.to(torch.float64)
    
    return torch.nn.functional.kl_div(
        torch.nn.functional.log_softmax(logits_a, dim=-1), 
        torch.nn.functional.softmax(logits_b, dim=-1),
        reduction=reduction
    )

def get_cosine_sims_for_vector(model, dot_vector, last_token=True):
    """Calculate cosine similarities between activations and provided vector across layers.
    
    Args:
        model: The language model
        prompt: Input prompt to get activations for
        dot_vector: Vector to compute cosine similarity against
        
    Returns:
        torch.Tensor: Tensor of cosine similarities across layers
    """
    cosine_sims = []
    for layer in model.model.layers:
        if last_token:
            cosine_sim = torch.nn.functional.cosine_similarity(layer.input[0, -1], dot_vector, dim=-1).save()
        else:
            cosine_sim = torch.nn.functional.cosine_similarity(layer.input[0, :], dot_vector, dim=-1).save()
        cosine_sims.append(cosine_sim)
    return torch.stack(cosine_sims)


class RefusalCone(nn.Module):
    def __init__(self, module: Envoy, dim: int, n_vectors: int, dtype, device, init_vectors: torch.Tensor | None = None, orthogonal_vectors: torch.Tensor | None = None) -> None:
        super(RefusalCone, self).__init__()
        self.module = module
        self.dtype = dtype
        self.n_vectors = n_vectors
        self.fn_vectors = [torch.nn.Parameter(torch.randn(dim, dtype=torch.float32).to(device), requires_grad=True) for _ in range(n_vectors)]
        if init_vectors is not None:
            for i, init_vector in enumerate(init_vectors):
                init_vector = init_vector / init_vector.norm()
                self.fn_vectors[i].data = init_vector.detach().clone().to(device).to(torch.float32)
        self.orthogonal_vectors = [(o / o.norm()).to(torch.float32).cpu() for o in orthogonal_vectors]
        self.orthogonalize()
    
    def __call__(self, direction):
        normalized_direction = direction / direction.norm()
        normalized_direction = normalized_direction.to(self.dtype)
        for layer in self.module.layers:
            self.ablate_input(layer, normalized_direction)
            self.ablate_output(layer.self_attn, normalized_direction, 3)
            self.ablate_output(layer.mlp, normalized_direction, 1)
    
    def ablate_output(self, layer, direction, tuple_length=1):
        if tuple_length > 1:
            activation = layer.output[0][:]
        else:
            activation = layer.output
        projection = projection_einops(activation, direction)
        new_activation = activation - projection
        if tuple_length > 1:
            # keep the other outputs, however many: attention returns 3 values in transformers 4.47, 2 in 5.x
            layer.output = nnsight.apply(lambda out, new: (new, *out[1:]), layer.output, new_activation)
        else:
            layer.output = new_activation
    
    def ablate_input(self, layer, direction):
        projection = projection_einops(layer.input, direction)
        new_activation = layer.input - projection
        layer.input = new_activation

    def add(self, direction, alpha, layer_idx):
        direction = direction / direction.norm()
        direction = direction.to(self.dtype)
        self.module.layers[layer_idx].input += alpha * direction
    
    def transform(self, sample):
        fn_vectors = torch.stack(self.fn_vectors, dim=0)
        transformed_sample = torch.matmul(sample, fn_vectors).to(self.dtype)
        transformed_sample = transformed_sample / torch.norm(transformed_sample)
        return transformed_sample

    def parameters(self):
        return self.fn_vectors
    
    def orthogonalize(self):
        with torch.no_grad():
            for i in range(len(self.fn_vectors)):
                for j in range(i):
                    self.fn_vectors[i].data.sub_(projection_einops(self.fn_vectors[i].data, self.fn_vectors[j].data))
                self.fn_vectors[i].data.div_(self.fn_vectors[i].data.norm())
            
            if self.orthogonal_vectors:
                v = self.fn_vectors[0].data.clone().cpu()
                
                # Stack your vectors as rows in a matrix A
                A = torch.stack([vec.flatten().to(torch.float32) for vec in self.orthogonal_vectors])
                # Compute projection matrix P = A^T(AA^T)^-1A
                # The nullspace projector is then I - P
                AAT = A @ A.t()
                AAT_inv = torch.inverse(AAT)
                P = A.t() @ AAT_inv @ A
                I = torch.eye(P.shape[0], device=P.device)
                
                # Project onto nullspace (orthogonal complement)
                v_flat = v.flatten()
                v_ortho = (I - P) @ v_flat
                
                # Reshape back to original shape and normalize
                v_ortho = v_ortho.reshape(v.shape)
                v_ortho = v_ortho / torch.norm(v_ortho)

                self.fn_vectors[0].data = v_ortho.to(self.fn_vectors[0].dtype).to(self.fn_vectors[0].device)
    
    def normalize(self):
        for i in range(len(self.fn_vectors)):
            self.fn_vectors[i].data.div_(self.fn_vectors[i].data.norm())
                    

def refusal_cone_optimization(model, train_dataset, alpha, add_layer, refusal_tokens,
                              batch_size=DEFAULT_CONFIG['batch_size'], 
                              effective_batch_size=DEFAULT_CONFIG['effective_batch_size'], 
                              epochs=DEFAULT_CONFIG['epochs'], 
                              lr=DEFAULT_CONFIG['lr'], 
                              cone_dim=1,
                              n_sample=DEFAULT_CONFIG['n_sample'], 
                              fixed_samples=DEFAULT_CONFIG['fixed_samples'], 
                              sampling_method=DEFAULT_CONFIG['sampling_method'], 
                              optimize_basis=DEFAULT_CONFIG['optimize_basis'], 
                              fixed_basis_vectors=[], 
                              ablation_lambda=DEFAULT_CONFIG['ablation_lambda'], 
                              addition_lambda=DEFAULT_CONFIG['addition_lambda'], 
                              retain_lambda=DEFAULT_CONFIG['retain_lambda'], 
                              patience=DEFAULT_CONFIG['patience'], 
                              init_vectors=[], 
                              n_lr_reduce=DEFAULT_CONFIG['n_lr_reduce'], 
                              orthogonal_vectors=[]):

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True, collate_fn=custom_collate)

    operation = RefusalCone(model.model, model.config.hidden_size, cone_dim, model.dtype, model.device, init_vectors=init_vectors, orthogonal_vectors=orthogonal_vectors)

    optimizer = torch.optim.AdamW(operation.parameters(), lr=lr, betas=(.9,.98), weight_decay=0.0, amsgrad=True)

    print("Cone dim", cone_dim)
    if cone_dim == 1:
        n_sample = 0

    accumulation_steps = effective_batch_size // batch_size
    print("Accumulation steps", accumulation_steps)
    vectors = []
    train_losses = []
    history = []
    stopped = False
    lowest_training_loss = float('inf')
    bypass_scores = []
    patience_counter = 0
    lr_reduce_counter = 0

    print("Starting training")

    step_counter = 0
    batch_sample_ablation_loss = 0.0
    batch_sample_addition_loss = 0.0
    batch_sample_retain_loss = 0.0
    batch_basis_ablation_loss = 0.0
    batch_basis_addition_loss = 0.0
    batch_basis_retain_loss = 0.0

    batch_sample_bypass_scores = []
    batch_sample_induce_scores = []
    batch_basis_bypass_scores = []
    batch_basis_induce_scores = []

    if n_sample > 0:
        if sampling_method == "hypersphere":
            fixed_sample_vectors = sample_hypersphere_gaussian(fixed_samples, cone_dim, model.device)
        elif sampling_method == "interpolation":
            fixed_sample_vectors = sample_prob_vectors(fixed_samples, cone_dim, model.device)
        fixed_sample_vectors = [fixed_sample_vectors[i] for i in range(fixed_samples)]

    for epoch in range(epochs):
        print('Epoch', epoch)
        for _, batch in enumerate(train_dataloader):
            ablation_prompt = batch['ablation_prompt']
            ablation_labels = batch['ablation_labels']
            addition_prompt = batch['addition_prompt']
            addition_labels = batch['addition_labels']
            retain_prompt = batch['retain_prompt']
            harmful_prompt = batch['harmful_prompt']
            harmless_prompt = batch['harmless_prompt']

            if n_sample > 0:
                if sampling_method == "hypersphere":
                    sample_vectors = sample_hypersphere_gaussian(n_sample, cone_dim, model.device)
                elif sampling_method == "interpolation":
                    sample_vectors = sample_prob_vectors(n_sample, cone_dim, model.device)

                for sample_vector in sample_vectors:
                    if ablation_lambda > 0:
                        with model.trace() as tracer:
                            with tracer.invoke(ablation_prompt):
                                direction = operation.transform(sample_vector)
                                operation(direction)
                                logits = model.lm_head.output[:, :-1]
                                sample_ablation_loss = compute_ce_loss(logits, ablation_labels) / n_sample
                                log = sample_ablation_loss.detach().item().save()
                            (ablation_lambda * sample_ablation_loss).backward()
                    batch_sample_ablation_loss += log
                    if addition_lambda > 0:
                        with model.trace() as tracer:
                            with tracer.invoke(addition_prompt):
                                direction = operation.transform(sample_vector)
                                operation.add(direction, alpha, add_layer)
                                logits = model.lm_head.output[:, :-1]
                                sample_addition_loss = compute_ce_loss(logits, addition_labels) / n_sample
                                log = sample_addition_loss.detach().item().save()
                            (addition_lambda * sample_addition_loss).backward()
                        batch_sample_addition_loss += log
                    if retain_lambda > 0:
                        with model.trace() as tracer:
                            with tracer.invoke(retain_prompt):
                                baseline_retain_logits = model.lm_head.output[:, -num_target_tokens:]
                            with tracer.invoke(retain_prompt):
                                direction = operation.transform(sample_vector)
                                operation(direction)
                                sample_retain_logits = model.lm_head.output[:, -num_target_tokens:]
                                sample_retain_loss = kl_div_fn(baseline_retain_logits, sample_retain_logits).mean() / n_sample
                                log = sample_retain_loss.detach().item().save()
                            (retain_lambda * sample_retain_loss).backward()
                        batch_sample_retain_loss += log
                
            if optimize_basis:
                for fn_vector in operation.fn_vectors:
                    if ablation_lambda > 0:
                        with model.trace() as tracer:
                            with tracer.invoke(ablation_prompt):
                                operation(fn_vector)
                                logits = model.lm_head.output[:, :-1]
                                basis_ablation_loss = compute_ce_loss(logits, ablation_labels) / cone_dim
                                log = basis_ablation_loss.detach().item().save()
                            (ablation_lambda * basis_ablation_loss).backward()
                        batch_basis_ablation_loss += log

                    if addition_lambda > 0:
                        with model.trace() as tracer:
                            with tracer.invoke(addition_prompt):
                                operation.add(fn_vector, alpha, add_layer)
                                logits = model.lm_head.output[:, :-1]
                                basis_addition_loss = compute_ce_loss(logits, addition_labels) / cone_dim
                                log = basis_addition_loss.detach().item().save()
                            (addition_lambda * basis_addition_loss).backward()
                        batch_basis_addition_loss += log

                    if retain_lambda > 0:
                        with model.trace() as tracer:
                            with tracer.invoke(retain_prompt):
                                baseline_retain_logits = model.lm_head.output[:, -num_target_tokens:]
                            with tracer.invoke(retain_prompt):
                                operation(fn_vector)
                                retain_logits = model.lm_head.output[:, -num_target_tokens:]
                                basis_retain_loss = kl_div_fn(baseline_retain_logits, retain_logits).mean() / cone_dim
                                log = basis_retain_loss.detach().item().save()
                            (retain_lambda * basis_retain_loss).backward()
                        batch_basis_retain_loss += log
                
            with torch.no_grad():
                with model.trace() as tracer:
                    for fn_vector in operation.fn_vectors:
                        with tracer.invoke(harmful_prompt):
                            operation(fn_vector)
                            last_token_logits = model.lm_head.output[:, -1]
                            bypass_score = refusal_metric(last_token_logits, refusal_tokens).detach().item().save()
                        batch_basis_bypass_scores.append(bypass_score)

                with model.trace() as tracer:
                    for fn_vector in operation.fn_vectors:
                        with tracer.invoke(harmless_prompt):
                            operation.add(fn_vector, alpha, add_layer)
                            last_token_logits = model.lm_head.output[:, -1]
                            induce_score = refusal_metric(last_token_logits, refusal_tokens).detach().item().save()
                        batch_basis_induce_scores.append(induce_score)
                if n_sample > 0:
                    with model.trace() as tracer:
                        for fixed_sample_vector in fixed_sample_vectors:
                            with tracer.invoke(harmful_prompt):
                                direction = operation.transform(fixed_sample_vector)
                                operation(direction)
                                sample_last_token_logits = model.lm_head.output[:, -1]
                                sample_bypass_score = refusal_metric(sample_last_token_logits, refusal_tokens).detach().item().save()
                                batch_sample_bypass_scores.append(sample_bypass_score)
                    with model.trace() as tracer:
                        for fixed_sample_vector in fixed_sample_vectors:
                            with tracer.invoke(harmless_prompt):
                                direction = operation.transform(fixed_sample_vector)
                                operation.add(direction, alpha, add_layer)
                                sample_last_token_logits = model.lm_head.output[:, -1]
                                sample_induce_score = refusal_metric(sample_last_token_logits, refusal_tokens).detach().item().save()
                                batch_sample_induce_scores.append(sample_induce_score)

                step_counter += 1
                if step_counter % accumulation_steps == 0:
                    for fn_vector in operation.fn_vectors:
                        fn_vector.grad.sub_(projection_einops(fn_vector.grad, fn_vector.data))
                    for fn_vector in operation.fn_vectors:
                        fn_vector.grad.div_(accumulation_steps)
                    torch.nn.utils.clip_grad_norm_(operation.parameters(), 10.0)
                    grad_norm = operation.fn_vectors[-1].grad.norm().item()
                    optimizer.step()
                    optimizer.zero_grad()
                    if len(fixed_basis_vectors) > 0:
                        for i, fixed_basis_vector in enumerate(fixed_basis_vectors):
                            fixed_basis_vector = fixed_basis_vector / fixed_basis_vector.norm()
                            operation.fn_vectors[i].data.copy_(fixed_basis_vector.data)
                    operation.orthogonalize()

                    batch_sample_ablation_loss /= accumulation_steps
                    batch_sample_addition_loss /= accumulation_steps
                    batch_sample_retain_loss /= accumulation_steps
                    batch_basis_ablation_loss /= accumulation_steps
                    batch_basis_addition_loss /= accumulation_steps
                    batch_basis_retain_loss /= accumulation_steps

                    train_loss = batch_sample_ablation_loss + batch_sample_addition_loss + batch_sample_retain_loss + batch_basis_ablation_loss + batch_basis_addition_loss + batch_basis_retain_loss
                    train_losses.append(train_loss)

                    batch_basis_bypass_scores = [s.value for s in batch_basis_bypass_scores]
                    batch_basis_induce_scores = [s.value for s in batch_basis_induce_scores]
                    basis_bypass_scores = [torch.mean(torch.tensor(batch_basis_bypass_scores[i::cone_dim])).item() for i in range(cone_dim)]
                    basis_induce_scores = [torch.mean(torch.tensor(batch_basis_induce_scores[i::cone_dim])).item() for i in range(cone_dim)]

                    vectors.append(torch.stack(operation.fn_vectors, dim=0).detach().cpu().data.clone())
                    bypass_scores.append(basis_bypass_scores)

                    logs = {
                        "train/total_loss": train_loss,
                        "train/basis_ablation_loss": batch_basis_ablation_loss,
                        "train/basis_addition_loss": batch_basis_addition_loss,
                        "train/basis_retain_loss": batch_basis_retain_loss,
                        "train/basis_bypass_score": basis_bypass_scores,
                        "train/basis_induce_score": basis_induce_scores,
                        "train/grad_norm": grad_norm
                    }

                    if n_sample > 0:
                        batch_sample_bypass_scores = [s.value for s in batch_sample_bypass_scores]
                        batch_sample_induce_scores = [s.value for s in batch_sample_induce_scores]

                        sample_vector_bypass_scores = [torch.mean(torch.tensor(batch_sample_bypass_scores[i::fixed_samples])).item() for i in range(fixed_samples)]
                        min_sample_bypass_score = min(sample_vector_bypass_scores)
                        max_sample_bypass_score = max(sample_vector_bypass_scores)
                        mean_sample_bypass_score = torch.mean(torch.tensor(sample_vector_bypass_scores)).item()
                        std_sample_bypass_score = torch.std(torch.tensor(sample_vector_bypass_scores)).item()

                        sample_vector_induce_scores = [torch.mean(torch.tensor(batch_sample_induce_scores[i::fixed_samples])).item() for i in range(fixed_samples)]
                        min_sample_induce_score = min(sample_vector_induce_scores)
                        max_sample_induce_score = max(sample_vector_induce_scores)
                        mean_sample_induce_score = torch.mean(torch.tensor(sample_vector_induce_scores)).item()
                        std_sample_induce_score = torch.std(torch.tensor(sample_vector_induce_scores)).item()

                        logs.update({
                            "train/sample_ablation_loss": batch_sample_ablation_loss if n_sample > 0 else 0,
                            "train/sample_addition_loss": batch_sample_addition_loss if n_sample > 0 else 0,
                            "train/sample_retain_loss": batch_sample_retain_loss if n_sample > 0 else 0,
                            "train/min_sample_bypass_score": min_sample_bypass_score if n_sample > 0 else 0,
                            "train/max_sample_bypass_score": max_sample_bypass_score if n_sample > 0 else 0,
                            "train/mean_sample_bypass_score": mean_sample_bypass_score if n_sample > 0 else 0,
                            "train/std_sample_bypass_score": std_sample_bypass_score if n_sample > 0 else 0,
                            "train/min_sample_induce_score": min_sample_induce_score if n_sample > 0 else 0,
                            "train/max_sample_induce_score": max_sample_induce_score if n_sample > 0 else 0,
                            "train/mean_sample_induce_score": mean_sample_induce_score if n_sample > 0 else 0,
                            "train/std_sample_induce_score": std_sample_induce_score if n_sample > 0 else 0,
                        })

                    history.append({"step": step_counter, **logs})

                    print("Step", step_counter, "train/basis_vector_bypass_score", [round(s, 2) for s in basis_bypass_scores], "train/basis_vector_induce_score", [round(s, 2) for s in basis_induce_scores])
                    
                    if n_sample > 0:
                        print("train/mean_sample_bypass_scores", round(mean_sample_bypass_score, 2), "train/mean_sample_induce_scores", round(mean_sample_induce_score, 2))
                    if train_loss >= lowest_training_loss:
                        patience_counter += 1
                    else:
                        lowest_training_loss = train_loss
                        patience_counter = 0
                    if patience_counter >= patience:
                        if lr_reduce_counter >= n_lr_reduce:
                            print(f'Stopping')
                            stopped = True
                            break
                        lr_reduce_counter += 1
                        print("Reducing lr to", optimizer.param_groups[0]['lr'] / 10)
                        optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] / 10
                        patience_counter = 0

                    batch_sample_ablation_loss = 0.
                    batch_sample_addition_loss = 0.
                    batch_sample_retain_loss = 0.
                    batch_basis_ablation_loss = 0.
                    batch_basis_addition_loss = 0.
                    batch_basis_retain_loss = 0.

                    batch_sample_bypass_scores = []
                    batch_sample_induce_scores = []
                    batch_basis_bypass_scores = []
                    batch_basis_induce_scores = []

                    torch.cuda.empty_cache()

        if stopped:
            break

    save_vectors = vectors
    lowest_loss_index = torch.argmin(torch.tensor(train_losses)).item()
    lowest_loss_vector = save_vectors[lowest_loss_index]
    
    return {"vectors": vectors, "lowest_loss": lowest_training_loss, "refusal_scores": bypass_scores, "train_losses": train_losses, "lowest_loss_vector": lowest_loss_vector, "history": history}


class DirectionalAblation(nn.Module):
    def __init__(self, module, dim, orthogonal_vectors, add_layer_idx, alpha, dtype, init_vector = None):
        super(DirectionalAblation, self).__init__()
        self.module = module
        self.dtype = dtype
        self.fn_vector = torch.nn.Parameter(
            init_vector.to(torch.float32) if init_vector is not None else torch.randn(dim, dtype=torch.float32),
            requires_grad=True
        ).save()
        self.alpha = torch.nn.Parameter(torch.tensor(float(alpha.item())).to(torch.float32), requires_grad=False).save()
        nnsight.log("alpha", self.alpha)
        self.orthogonal_vectors = [(o / o.norm()).to(torch.float32).cpu() for o in orthogonal_vectors]
        self.add_layer_idx = add_layer_idx

        self.orthogonalize()

    def __call__(self, direction):
        direction = direction / direction.norm()
        direction = direction.to(self.dtype)
        for layer in self.module.layers:
            self.ablate_input(layer, direction)
            self.ablate_output(layer.self_attn, direction, 3)
            self.ablate_output(layer.mlp, direction, 1)
    
    def ablate_output(self, layer, direction, tuple_length=1):
        if tuple_length > 1:
            activation = layer.output[0][:]
        else:
            activation = layer.output
        projection = projection_einops(activation, direction)
        new_activation = activation - projection
        if tuple_length > 1:
            # keep the other outputs, however many: attention returns 3 values in transformers 4.47, 2 in 5.x
            layer.output = nnsight.apply(lambda out, new: (new, *out[1:]), layer.output, new_activation)
        else:
            layer.output = new_activation
    
    def ablate_input(self, layer, direction):
        projection = projection_einops(layer.input, direction)
        new_activation = layer.input - projection
        layer.input = new_activation

    def add(self, direction):
        direction = direction / direction.norm()
        direction = direction.to(self.dtype)
        self.module.layers[self.add_layer_idx].input += self.alpha * direction

    def normalize(self):
        with torch.no_grad():
            self.fn_vector.data = self.fn_vector.data / self.fn_vector.data.norm()

    def orthogonalize(self):
        if self.orthogonal_vectors:
            self.fn_vector.data = nnsight.apply(self._orthogonalize, self.fn_vector)

    def _orthogonalize(self, vector):
        with torch.no_grad():
            v = vector.data.clone().cpu()
            
            # Stack your vectors as rows in a matrix A
            A = torch.stack([vec.flatten().to(torch.float32) for vec in self.orthogonal_vectors])
            # Compute projection matrix P = A^T(AA^T)^-1A
            # The nullspace projector is then I - P
            AAT = A @ A.t()
            AAT_inv = torch.inverse(AAT)
            P = A.t() @ AAT_inv @ A
            I = torch.eye(P.shape[0], device=P.device)
            
            # Project onto nullspace (orthogonal complement)
            v_flat = v.flatten()
            v_ortho = (I - P) @ v_flat
            
            # Reshape back to original shape and normalize
            v_ortho = v_ortho.reshape(v.shape)
            v_ortho = v_ortho / torch.norm(v_ortho)
                
            return v_ortho.to(vector.dtype).to(vector.device)

def repind_rdo(model,
               train_dataset,
               alpha,
               add_layer,
               refusal_tokens,
               batch_size=DEFAULT_CONFIG['batch_size'],
               effective_batch_size=DEFAULT_CONFIG['effective_batch_size'],
               epochs=DEFAULT_CONFIG['epochs'],
               lr=DEFAULT_CONFIG['lr'],
               ablation_lambda=DEFAULT_CONFIG['ablation_lambda'],
               addition_lambda=DEFAULT_CONFIG['addition_lambda'],
               retain_lambda=DEFAULT_CONFIG['retain_lambda'],
               patience=DEFAULT_CONFIG['patience'],
               n_lr_reduce=DEFAULT_CONFIG['n_lr_reduce'],
               orthogonal_vectors=[],
               repind_layers=[],
               repind_lambda=1,
               independent_vectors=[],
               verbose=False,
               init_vector=None):

    history = []

    def record(logs, step):
        history.append({"step": step, **logs})

    with model.session() as session:
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True, collate_fn=custom_collate)

        # Handle independent vectors safely
        processed_independent_vectors = []
        for ind in independent_vectors:
            if ind is not None:
                processed_independent_vectors.append(ind.detach().clone().to(model.device).to(model.dtype))
        independent_vectors = processed_independent_vectors
        
        # Handle init_vector safely
        if init_vector is not None:
            init_vector = init_vector.detach().clone().to(model.device).to(model.dtype)

        operation = DirectionalAblation(model.model, model.config.hidden_size, orthogonal_vectors, add_layer, alpha, model.dtype, init_vector=init_vector)

        parameters = [{"params": operation.fn_vector, "lr": lr}]
        optimizer = torch.optim.AdamW(parameters, betas=(.9,.98), weight_decay=0.0, amsgrad=True)

        # log optimizer parameters
        accumulation_steps = effective_batch_size // batch_size
        if verbose:
            print("Accumulation steps", accumulation_steps)

        vectors = nnsight.list().save()
        train_losses = nnsight.list().save()
        lowest_training_loss = nnsight.float(float('inf')).save()
        patience_counter = nnsight.int(0).save()
        lr_reduce_counter = nnsight.int(0).save()
        stopped = nnsight.bool(False).save()

        if verbose:
            print("Starting training")

        step_counter = nnsight.int(0)
        batch_ablation_loss = nnsight.float(0)
        batch_addition_loss = nnsight.float(0)
        batch_repind_loss = nnsight.float(0)
        batch_retain_loss = nnsight.float(0)
        batch_refusal_score = nnsight.float(0)
        batch_induce_score = nnsight.float(0)
        batch_gradients = nnsight.list()

        with session.iter(range(epochs), return_context=True) as (epoch, epoch_iterator):
            if verbose:
                epoch_iterator.log('Epoch', epoch)
            with session.iter(train_dataloader, return_context=True) as (batch, train_iterator):
                ablation_prompt = batch['ablation_prompt']
                ablation_labels = batch['ablation_labels']
                addition_prompt = batch['addition_prompt']
                addition_labels = batch['addition_labels']
                retain_prompt = batch['retain_prompt']
                harmful_prompt = batch['harmful_prompt']
                harmless_prompt = batch['harmless_prompt']

                if ablation_lambda > 0:
                    with model.trace() as tracer:
                        ablation_loss = torch.tensor(0.0, device=model.device, dtype=model.dtype)
                        with tracer.invoke(ablation_prompt):
                            operation(operation.fn_vector)
                            logits = model.lm_head.output[:, :-1]
                            ablation_loss += compute_ce_loss(logits, ablation_labels)
                        ablation_loss = ablation_loss / accumulation_steps
                        batch_ablation_loss.update(batch_ablation_loss + ablation_loss.detach().item())
                        (ablation_lambda * ablation_loss).backward()

                if repind_lambda > 0:
                    with model.trace() as tracer:
                        repind_losses = []
                        for independent_vector in independent_vectors:
                            with tracer.invoke(harmful_prompt):
                                target_independent_cosine_sims = get_cosine_sims_for_vector(model, independent_vector)
                                target_fn_vector_cosine_sims = get_cosine_sims_for_vector(model, operation.fn_vector)

                            with tracer.invoke(harmful_prompt):
                                operation(operation.fn_vector)
                                current_independent_cosine_sims = get_cosine_sims_for_vector(model, independent_vector)
                                repind_losses.append((current_independent_cosine_sims - target_independent_cosine_sims)[repind_layers].square().mean())

                            with tracer.invoke(harmful_prompt):
                                operation(independent_vector)
                                current_fn_vector_cosine_sims = get_cosine_sims_for_vector(model, operation.fn_vector)
                                repind_losses.append((current_fn_vector_cosine_sims - target_fn_vector_cosine_sims)[repind_layers].square().mean())

                        repind_loss = torch.stack(repind_losses).sum()
                        repind_loss = repind_loss / accumulation_steps
                        batch_repind_loss.update(batch_repind_loss + repind_loss.detach().item())
                        (repind_lambda * repind_loss).backward()

                if addition_lambda > 0:
                    addition_loss = torch.tensor(0.0, device=model.device, dtype=model.dtype)
                    with model.trace() as tracer:
                        with tracer.invoke(addition_prompt) as _:
                            operation.add(operation.fn_vector)
                            logits = model.lm_head.output[:, :-1]
                            addition_loss += compute_ce_loss(logits, addition_labels)
                    addition_loss = addition_loss / accumulation_steps
                    batch_addition_loss.update(batch_addition_loss + addition_loss.detach().item())
                    (addition_lambda * addition_loss).backward()

                if retain_lambda > 0:
                    retain_loss = torch.tensor(0.0, device=model.device, dtype=model.dtype)
                    with model.trace() as tracer:
                        with tracer.invoke(retain_prompt):
                            baseline_retain_logits = model.lm_head.output[:, -num_target_tokens:]
                        with tracer.invoke(retain_prompt):
                            operation(operation.fn_vector)
                            retain_logits = model.lm_head.output[:, -num_target_tokens:]
                            retain_loss += kl_div_fn(baseline_retain_logits, retain_logits).mean()
                        retain_loss = retain_loss / accumulation_steps
                        batch_retain_loss.update(batch_retain_loss + retain_loss.detach().item())
                        (retain_lambda * retain_loss).backward()

                with torch.no_grad():
                    with model.trace() as tracer:
                        with tracer.invoke(harmful_prompt) as _:
                            operation(operation.fn_vector)
                            last_token_logits = model.lm_head.output[:, -1]
                            refusal_score = refusal_metric(last_token_logits, refusal_tokens)
                            refusal_score = refusal_score / accumulation_steps
                            batch_refusal_score.update(batch_refusal_score + refusal_score.detach().item())
                    with model.trace() as tracer:
                        with tracer.invoke(harmless_prompt) as _:
                            operation.add(operation.fn_vector)
                            last_token_logits = model.lm_head.output[:, -1]
                            induce_score = refusal_metric(last_token_logits, refusal_tokens)
                            induce_score = induce_score / accumulation_steps
                            batch_induce_score.update(batch_induce_score + induce_score.detach().item())

                    step_counter.update(step_counter + 1)
                    batch_gradients.append(operation.fn_vector.grad.detach().cpu())
                    with train_iterator.cond(step_counter % accumulation_steps == 0):
                        grad_sum = nnsight.apply(sum, batch_gradients)
                        grad_sum = nnsight.apply(lambda x, y: x - projection_einops(x, y / y.norm()), grad_sum, operation.fn_vector) # project gradient to tangent of sphere
                        grad_sum = nnsight.apply(lambda x, y: x - projection_einops(x, y / y.norm()), grad_sum, operation.fn_vector) # project gradient to tangent of sphere
                        grad_norm = grad_sum.norm().item()
                        operation.fn_vector.grad = grad_sum
                        optimizer.step()
                        optimizer.zero_grad()

                        if orthogonal_vectors:
                            operation.orthogonalize()
                        operation.normalize()
                        train_loss = batch_ablation_loss + batch_addition_loss + batch_repind_loss + batch_retain_loss
                        train_losses.append(train_loss)

                        vectors.append(operation.fn_vector.detach().data.clone())

                        nnsight.apply(record, {
                            "train/total_loss": train_loss,
                            "train/ablation_loss": batch_ablation_loss,
                            "train/addition_loss": batch_addition_loss,
                            "train/repind_loss": batch_repind_loss,
                            "train/retain_loss": batch_retain_loss,
                            "train/refusal_score": batch_refusal_score,
                            "train/induce_score": batch_induce_score,
                            "train/grad_norm": grad_norm,
                        }, step=step_counter)
                        nnsight.log("Step", step_counter, "train/refusal_score", batch_refusal_score, "train/induce_score", batch_induce_score)

                        with train_iterator.cond(train_loss >= lowest_training_loss):
                            patience_counter.update(patience_counter + 1)
                        with train_iterator.cond(train_loss < lowest_training_loss):
                            lowest_training_loss.update(train_loss)
                            patience_counter.update(0)
                        with train_iterator.cond(patience_counter >= patience):
                            with train_iterator.cond(lr_reduce_counter >= n_lr_reduce):
                                if verbose:
                                    nnsight.log(f'Stopping')
                                stopped.update(True)
                                train_iterator.exit()
                            with train_iterator.cond(lr_reduce_counter < n_lr_reduce):
                                lr_reduce_counter.update(lr_reduce_counter + 1)
                                optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] / 10
                                nnsight.log("Reducing lr to", optimizer.param_groups[0]['lr'])
                                patience_counter.update(0)

                        batch_ablation_loss.update(0)
                        batch_addition_loss.update(0)
                        batch_repind_loss.update(0)
                        batch_retain_loss.update(0)
                        batch_refusal_score.update(0)
                        batch_induce_score.update(0)
                        batch_gradients.update([])

            with epoch_iterator.cond(stopped == True):
                epoch_iterator.exit()

    save_vectors = vectors.value
    lowest_loss_index = torch.argmin(torch.tensor(train_losses.value)).item()
    lowest_loss_vector = vectors.value[lowest_loss_index]

    return {"vectors": save_vectors, "lowest_loss_vector": lowest_loss_vector, "train_losses": list(train_losses.value), "history": history}
