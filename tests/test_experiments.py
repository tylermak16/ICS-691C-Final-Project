import copy
from collections import Counter
from dataclasses import asdict

import pytest
import torch

from compositional_generalization.data import DatasetConfig, VariableBindingDataset
from compositional_generalization.experiment_data import (
    EncodedRecords, FullBatchStream, output_vocabulary, prepare_splits, semantic_key, trajectory_labels,
)
from compositional_generalization.experiments import feedback_losses, head_configs, state_digest
from compositional_generalization.models.transformer import BindingTransformer, TransformerConfig
from compositional_generalization.training.runner import TrainingConfig, seed_everything
from compositional_generalization.evaluate_cli import evaluate_checkpoint
from compositional_generalization.loss_sensitivity import sensitivity_batch


def config():
    return DatasetConfig(6, (1, 2, 3), 85, "balanced", 16, 64, 16, 0.5)


def test_absorbing_and_masked_states_have_explicit_labels():
    vocabulary = output_vocabulary(config())
    for length in (1, 2, 3):
        trajectory = [{"target": f"v{i + 1}"} for i in range(length - 1)] + [{"target": "val4"}]
        record = {"trajectory": trajectory}
        expected = [vocabulary.index(item["target"]) for item in trajectory]
        assert trajectory_labels(record, vocabulary) == expected + [68] * (3 - length)
        masked = expected + [-100] * (3 - length)
        masked[2] = 68
        assert trajectory_labels(record, vocabulary, "mask") == masked
    with pytest.raises(ValueError):
        trajectory_labels({"trajectory": [{"target": "val0"}]}, vocabulary, "unknown")


def test_semantic_key_ignores_binding_order_and_metadata():
    record = VariableBindingDataset(config())[0]
    changed = copy.deepcopy(record)
    changed["bindings"].reverse()
    changed["input_text"] = "irrelevant"
    changed["example_id"] = -100
    assert semantic_key(record) == semantic_key(changed)
    changed["query"] = next(item["variable"] for item in record["bindings"] if item["variable"] != record["query"])
    assert semantic_key(record) != semantic_key(changed)


def test_feedback_control_has_identical_architecture_initialization_and_weight_sum():
    digests = []
    for condition in ("final", "repeated", "intermediate"):
        seed_everything(11, True)
        model = BindingTransformer(88, TransformerConfig(num_layers=3), head_configs())
        digests.append(state_digest(model))
        losses = feedback_losses(condition)
        assert sum(spec.weight for spec in losses) == pytest.approx(1)
        assert len(losses) == (1 if condition == "final" else 3)
    assert len(set(digests)) == 1


def test_cached_input_boundary_and_matched_targets():
    records = list(VariableBindingDataset(config()))
    first = EncodedRecords(records, config())
    poisoned = copy.deepcopy(records)
    for record in poisoned:
        record["trajectory"] = [{"target": "val0"}]
        record["input_text"] = "TARGETS SHOULD NEVER BE INPUT"
    second = EncodedRecords(poisoned, config())
    assert torch.equal(first.inputs, second.inputs)
    assert torch.equal(first.masks, second.masks)
    for condition in ("final", "repeated", "intermediate"):
        batch = first.batch([0, 1], condition)
        assert set(batch["model_inputs"]) == {"input_ids", "attention_mask"}
        assert torch.equal(batch["model_inputs"]["input_ids"], first.inputs[:2])
        assert batch["targets"]["answer"].min() >= 64
        if condition != "intermediate":
            assert torch.equal(batch["targets"]["state1"], batch["targets"]["answer"])


def test_full_batches_wrap_and_resume_without_dropping_examples():
    stream = FullBatchStream(list(range(7)), 3, 19)
    first_epoch = []
    for _ in range(2):
        first_epoch.extend(stream.next_records())
    saved = stream.state_dict()
    expected = [stream.next_records() for _ in range(5)]
    assert all(len(batch) == 3 for batch in expected)
    restored = FullBatchStream(list(range(7)), 3, 19)
    restored.load_state_dict(saved)
    assert [restored.next_records() for _ in range(5)] == expected
    assert len(set(first_epoch + expected[0][:1])) == 7


def test_binding_pair_representation_uses_only_visible_fields():
    records = list(VariableBindingDataset(config()))
    first = EncodedRecords(records, config(), representation="binding_pairs")
    poisoned = copy.deepcopy(records)
    for record in poisoned:
        record["trajectory"] = [{"target": "val0"}]
        record["input_text"] = "PRIVATE TARGET"
    second = EncodedRecords(poisoned, config(), representation="binding_pairs")
    assert first.inputs.shape == (6, 17, 2)
    assert first.masks.shape == (6, 17)
    assert torch.equal(first.inputs, second.inputs)
    model = BindingTransformer(len(first.tokenizer.tokens), TransformerConfig(num_layers=3, embedding_dim=16,
                               num_heads=2, feedforward_dim=32, embedding_scale=1, input_representation="binding_pairs"), head_configs())
    batch = first.batch([0, 1], "intermediate")
    output = model(**batch["model_inputs"])
    assert output["hidden_states"][0].shape == (2, 17, 16)
    loss = torch.nn.functional.cross_entropy(output["logits"]["answer"], batch["targets"]["answer"])
    loss.backward()
    assert model.query_marker.grad.abs().sum() > 0


def test_split_audit_persists_membership_and_detects_tampering(tmp_path):
    manifest = prepare_splits(tmp_path, 13, train_a=6, train_b=9, validation=6, test_per_depth=2)
    assert manifest["semantic_cross_split_collisions"] == 0
    assert manifest["splits"]["B_train"]["statistics"]["distributions"]["depth"] == {1: 3, 2: 3, 3: 3}
    assert manifest["splits"]["test"]["statistics"]["count"] == 16
    assert prepare_splits(tmp_path, 13, train_a=6, train_b=9, validation=6, test_per_depth=2)["requested"] == manifest["requested"]
    path = tmp_path / "test.jsonl.gz"
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        prepare_splits(tmp_path, 13, train_a=6, train_b=9, validation=6, test_per_depth=2)


def test_generic_evaluator_loads_packed_experimental_checkpoint(tmp_path):
    records = list(VariableBindingDataset(config()))
    encoded = EncodedRecords(records, config(), representation="binding_pairs")
    model_config = TransformerConfig(num_layers=3, embedding_dim=8, num_heads=2, feedforward_dim=16, dropout=0,
                                    input_representation="binding_pairs", embedding_scale=1)
    heads = head_configs()
    model = BindingTransformer(len(encoded.tokenizer.tokens), model_config, heads)
    path = tmp_path / "checkpoint.pt"
    torch.save({"checkpoint_version": 1, "model": model.state_dict(), "counters": {"step": 0},
                "tokenizer": {**encoded.tokenizer.state_dict(), "output_vocabulary": encoded.vocabulary},
                "config": {"model": asdict(model_config), "heads": {name: asdict(head) for name, head in heads.items()},
                           "training": asdict(TrainingConfig(device="cpu", cpu_threads=1)), "output_vocabulary": encoded.vocabulary}}, path)
    report = evaluate_checkpoint(path, config(), "cpu", batch_size=2)
    assert report["metrics"]["count"] == 6
    assert set(report["metrics"]["accuracy_by_depth"]) == {"1", "2", "3"}


@pytest.mark.parametrize("variant", ["early_mask", "termination_mask"])
def test_sensitivity_masks_preserve_equal_example_weights_and_final_head(variant):
    encoded = EncodedRecords(list(VariableBindingDataset(config())), config(), representation="binding_pairs")
    masks = []
    for condition in ("repeated", "intermediate"):
        batch = sensitivity_batch(encoded, list(range(6)), condition, variant)
        targets = batch["targets"]
        weights = torch.stack([targets[f"{name}_weights"] for name in ("state1", "state2", "answer")], dim=1)
        torch.testing.assert_close(weights.sum(1), torch.ones(6))
        assert torch.all(weights[:, -1] > 0)
        assert torch.equal(targets["answer"], encoded.answers)
        masks.append(weights)
    torch.testing.assert_close(masks[0], masks[1])
