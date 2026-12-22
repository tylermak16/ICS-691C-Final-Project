"""Head-specific validation and component gradient diagnostics."""

from collections import defaultdict
from dataclasses import replace

import torch
from torch.nn import functional as F
from .models.transformer import compute_losses


@torch.no_grad()
def evaluate_feedback(model, batches, device, prediction_head="answer"):
    was_training = model.training
    model.eval()
    counts = defaultdict(lambda: {"correct": 0, "count": 0})
    inconsistent = defaultdict(lambda: {"correct": 0, "count": 0})
    heads = defaultdict(lambda: {"correct": 0, "count": 0})
    heads_by_depth = {name: defaultdict(lambda: {"correct": 0, "count": 0}) for name in ("layer1", "layer2", "answer")}
    total_loss = 0.0
    try:
        for batch in batches:
            output = model(**{key: tensor.to(device) for key, tensor in batch["model_inputs"].items()})["logits"]
            labels = batch["targets"]["answer"].to(device)
            total_loss += F.cross_entropy(output[prediction_head], labels, reduction="sum").item()
            correct = (output[prediction_head].argmax(-1) == labels).cpu().tolist()
            for depth, success, shortcut in zip(batch["depths"].tolist(), correct, batch["shortcut_consistent"].tolist(), strict=True):
                for table in ([counts] if shortcut else [counts, inconsistent]):
                    entry = table[str(depth)]
                    entry["correct"] += int(success)
                    entry["count"] += 1
            for name, target in (("layer1", "state1"), ("layer2", "state2"), ("answer", "answer")):
                gold = batch["targets"][target].to(device)
                valid = gold != -100
                heads[name]["correct"] += ((output[name].argmax(-1) == gold) & valid).sum().item()
                heads[name]["count"] += valid.sum().item()
                successes = (output[name].argmax(-1) == gold).cpu().tolist()
                for depth, success, active in zip(batch["depths"].tolist(), successes, valid.cpu().tolist(), strict=True):
                    if active:
                        heads_by_depth[name][str(depth)]["correct"] += int(success)
                        heads_by_depth[name][str(depth)]["count"] += 1
    finally:
        model.train(was_training)
    for table in (counts, inconsistent, heads):
        for entry in table.values():
            entry["accuracy"] = entry["correct"] / entry["count"] if entry["count"] else None
    for table in heads_by_depth.values():
        for entry in table.values():
            entry["accuracy"] = entry["correct"] / entry["count"]
    total = sum(entry["count"] for entry in counts.values())
    return {"loss": total_loss / total, "accuracy": sum(entry["correct"] for entry in counts.values()) / total,
            "count": total, "accuracy_by_depth": dict(counts), "shortcut_inconsistent_by_depth": dict(inconsistent),
            "head_accuracy": dict(heads), "head_accuracy_by_depth": {name: dict(values) for name, values in heads_by_depth.items()}}


def component_gradients(model, batch, specs, device):
    trunk = [parameter for name, parameter in model.named_parameters() if not name.startswith("heads.")]
    output = model(**{name: value.to(device) for name, value in batch["model_inputs"].items()})["logits"]
    vectors = {}
    weights = {}
    targets = {name: value.to(device) for name, value in batch["targets"].items()}
    for spec in specs:
        loss, _ = compute_losses(output, targets, [replace(spec, weight=1.0)])
        gradients = torch.autograd.grad(loss, trunk, retain_graph=True, allow_unused=True)
        vectors[spec.head] = torch.cat([torch.zeros_like(parameter).flatten() if gradient is None else gradient.flatten()
                                       for parameter, gradient in zip(trunk, gradients, strict=True)])
        weights[spec.head] = spec.weight
    norms = {name: vector.norm().item() for name, vector in vectors.items()}
    total_norm_mass = sum(norms.values())
    weighted_norms = {name: weights[name] * norm for name, norm in norms.items()}
    weighted_mass = sum(weighted_norms.values())
    final = vectors["answer"]
    return {"component_trunk_norms": norms,
            "component_norm_shares": {name: norm / total_norm_mass if total_norm_mass else None for name, norm in norms.items()},
            "weighted_component_trunk_norms": weighted_norms,
            "weighted_component_norm_shares": {name: norm / weighted_mass if weighted_mass else None for name, norm in weighted_norms.items()},
            "cosine_to_final": {name: F.cosine_similarity(vector.unsqueeze(0), final.unsqueeze(0)).item()
                                if norms[name] and norms["answer"] else None for name, vector in vectors.items()},
            "weighted_total_trunk_norm": sum(weights[name] * vector for name, vector in vectors.items()).norm().item(),
            "diagnostic_batch_size": len(batch["depths"]), "dropout_during_diagnostic": False}
