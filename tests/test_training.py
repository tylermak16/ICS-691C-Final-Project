import copy
from dataclasses import asdict
import json

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from compositional_generalization.data import DatasetConfig, SerializationConfig, VariableBindingDataset
from compositional_generalization.models.transformer import (
    BindingTransformer, HeadConfig, LossConfig, TransformerConfig, compute_losses,
)
from compositional_generalization.evaluate_cli import evaluate_checkpoint, main as evaluation_main
from compositional_generalization.train_cli import audit_datasets, load_config, run
from compositional_generalization.training.batching import (
    BatchStream, InputTokenizer, collate_records, model_text,
)
from compositional_generalization.training.runner import (
    TrainingConfig, evaluate, seed_everything, train,
)


@pytest.fixture(scope="module", autouse=True)
def small_cpu_tests():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def data_config(**kwargs):
    values = dict(num_examples=6, chain_lengths=(1, 2, 3), seed=83, length_sampling="balanced",
                  num_bindings=4, variable_pool_size=8, value_pool_size=3, distractor_reference_probability=0.5)
    values.update(kwargs)
    return DatasetConfig(**values)


def small_model(dropout=0.0, **kwargs):
    config = TransformerConfig(num_layers=2, embedding_dim=16, num_heads=2, feedforward_dim=32,
                               max_length=128, dropout=dropout, **kwargs)
    return BindingTransformer(50, config, {"answer": HeadConfig(2, 3), "aux": HeadConfig(1, 8, "token", 12)})


@pytest.mark.parametrize("positions", ["sinusoidal", "learned", "none"])
def test_hidden_states_heads_and_auxiliary_gradients(positions):
    seed_everything(13, True)
    model = small_model(positional_encoding=positions)
    ids = torch.tensor([[1, 2, 3, 0], [1, 4, 5, 6]])
    mask = ids != 0
    output = model(ids, mask)
    assert len(output["hidden_states"]) == 2
    assert all(state.shape == (2, 4, 16) for state in output["hidden_states"])
    assert output["logits"]["answer"].shape == (2, 3)
    assert output["logits"]["aux"].shape == (2, 4, 8)
    targets = {"answer": torch.tensor([1, 2]), "custom": torch.tensor([[1, 2, 3, -100], [2, 3, 4, 5]])}
    specs = [LossConfig("answer", "answer"), LossConfig("aux", "custom", weight=0.25)]
    total, parts = compute_losses(output["logits"], targets, specs)
    torch.testing.assert_close(total, parts["answer/answer/cross_entropy"] + 0.25 * parts["aux/custom/cross_entropy"])
    total.backward()
    assert model.heads["aux"][-1].weight.grad.abs().sum() > 0
    assert model.layers[0].self_attn.in_proj_weight.grad.abs().sum() > 0
    assert model.layers[1].self_attn.in_proj_weight.grad.abs().sum() > 0
    assert output["hidden_states"][0].requires_grad


def test_mse_all_ignored_and_invalid_targets():
    logits = {"aux": torch.randn(2, 3, requires_grad=True)}
    ignored, _ = compute_losses(logits, {"t": torch.full((2,), -100)}, [LossConfig("aux", "t")])
    assert ignored.item() == 0
    ignored.backward()
    assert torch.equal(logits["aux"].grad, torch.zeros(2, 3))
    loss, _ = compute_losses(logits, {"t": torch.ones(2, 3)}, [LossConfig("aux", "t", kind="mse")])
    torch.testing.assert_close(loss, F.mse_loss(logits["aux"], torch.ones(2, 3)))
    with pytest.raises(KeyError):
        compute_losses(logits, {}, [LossConfig("aux", "missing")])
    with pytest.raises(ValueError):
        compute_losses(logits, {"t": torch.ones(2, 1)}, [LossConfig("aux", "t", kind="mse")])
    with pytest.raises(ValueError):
        compute_losses(logits, {"t": torch.ones(2)}, [LossConfig("aux", "t")])
    with pytest.raises(ValueError):
        compute_losses(logits, {}, [LossConfig("aux", "t", weight=0)])


def test_weighted_cross_entropy_averages_active_heads_per_example():
    torch.manual_seed(29)
    logits = {"one": torch.randn(2, 3, requires_grad=True), "two": torch.randn(2, 3, requires_grad=True)}
    targets = {"a": torch.tensor([0, -100]), "b": torch.tensor([1, 0]),
               "a_weights": torch.tensor([0.5, 0.0]), "b_weights": torch.tensor([0.5, 1.0])}
    specs = [LossConfig("one", "a", kind="weighted_cross_entropy"), LossConfig("two", "b", kind="weighted_cross_entropy")]
    total, _ = compute_losses(logits, targets, specs)
    first = F.cross_entropy(logits["one"][:1], targets["a"][:1])
    second = F.cross_entropy(logits["two"], targets["b"], reduction="none")
    torch.testing.assert_close(total, (0.5 * first + 0.5 * second[0] + second[1]) / 2)
    total.backward()
    assert torch.equal(logits["one"].grad[1], torch.zeros(3))


@pytest.mark.parametrize("readout", ["cls", "mean", "last", "token"])
def test_padding_cannot_change_valid_outputs(readout):
    seed_everything(5, True)
    model = BindingTransformer(20, TransformerConfig(embedding_dim=8, num_heads=2, dropout=0), {"h": HeadConfig(2, 3, readout)})
    model.eval()
    ids = torch.tensor([[1, 2, 3, 0, 0]])
    mask = ids != 0
    changed = ids.clone()
    changed[0, 3:] = torch.tensor([9, 10])
    first = model(ids, mask)["logits"]["h"]
    second = model(changed, mask)["logits"]["h"]
    if readout == "token":
        first, second = first[:, :3], second[:, :3]
    torch.testing.assert_close(first, second)


def test_causal_mask_blocks_future_information():
    model = small_model(causal=True)
    model.eval()
    ids = torch.tensor([[1, 2, 3]])
    changed = torch.tensor([[1, 9, 10]])
    mask = torch.ones_like(ids, dtype=torch.bool)
    first = model(ids, mask)["hidden_states"]
    second = model(changed, mask)["hidden_states"]
    for left, right in zip(first, second, strict=True):
        torch.testing.assert_close(left[:, 0], right[:, 0])


@pytest.mark.parametrize("format", ["assignments", "json"])
@pytest.mark.parametrize("mode", ["lexical", "character"])
def test_input_boundary_rejects_metadata_leakage(format, mode):
    config = data_config(serialization=SerializationConfig(format=format))
    tokenizer = InputTokenizer(config, mode)
    original = VariableBindingDataset(config)[0]
    poisoned = copy.deepcopy(original)
    poisoned["input_text"] = "SECRET TARGET AND TRAJECTORY"
    poisoned["trajectory"] = [{"SECRET": "LEAK"}]
    poisoned["chain_length"] = 99
    poisoned["answer"] = "val2"
    poisoned["extra"] = "SECRET"
    for binding in poisoned["bindings"]:
        binding["trajectory"] = "SECRET"
    assert model_text(original, config.serialization) == model_text(poisoned, config.serialization)
    first = collate_records([original], tokenizer, 512)
    second = collate_records([poisoned], tokenizer, 512)
    for key in first["model_inputs"]:
        assert torch.equal(first["model_inputs"][key], second["model_inputs"][key])
    assert set(first["model_inputs"]) == {"input_ids", "attention_mask"}
    assert 99 == second["depths"].item()
    with pytest.raises(ValueError, match="never truncated"):
        collate_records([original], tokenizer, 2)
    with pytest.raises(ValueError, match="outside"):
        tokenizer.encode("UNDECLARED_IDENTIFIER")


def test_batch_stream_resume_across_epoch_and_short_batches():
    dataset = list(range(7))
    original = BatchStream(dataset, 3, 7)
    assert len(original.next_records()) == 3
    assert len(original.next_records()) == 3
    state = original.state_dict()
    expected = [original.next_records() for _ in range(6)]
    assert len(expected[0]) == 1
    restored = BatchStream(dataset, 3, 7)
    restored.load_state_dict(state)
    assert [restored.next_records() for _ in range(6)] == expected
    with pytest.raises(ValueError, match="does not match"):
        BatchStream(dataset, 2, 7).load_state_dict(state)


def test_accuracy_and_loss_are_example_weighted_by_depth():
    class FixedModel(nn.Module):
        def forward(self, input_ids, attention_mask):
            return {"logits": {"answer": F.one_hot(input_ids[:, 0], 2).float() * 4}}

    model = FixedModel()
    model.train()
    def batch(predictions, labels, depths):
        return {"model_inputs": {"input_ids": torch.tensor(predictions).unsqueeze(1), "attention_mask": torch.ones(len(labels), 1, dtype=torch.bool)},
                "targets": {"answer": torch.tensor(labels)}, "depths": torch.tensor(depths)}
    batches = [batch([0, 1], [0, 0], [1, 3]), batch([1], [1], [3])]
    report = evaluate(model, batches, "cpu")
    assert model.training
    assert report["accuracy"] == 2 / 3
    assert report["accuracy_by_depth"] == {"1": {"correct": 1, "count": 1, "accuracy": 1.0}, "3": {"correct": 1, "count": 2, "accuracy": 0.5}}
    expected = F.cross_entropy(torch.tensor([[4., 0.], [0., 4.], [0., 4.]]), torch.tensor([0, 0, 1]))
    assert report["loss"] == pytest.approx(expected.item())


def run_tiny(output, max_steps=4, resume=None):
    settings = TrainingConfig(max_steps=max_steps, batch_size=4, device="cpu", seed=12,
                              log_every=2, validate_every=2, checkpoint_every=2, warmup_steps=1, cpu_threads=1)
    seed_everything(settings.seed, True)
    dataset = VariableBindingDataset(data_config())
    tokenizer = InputTokenizer(dataset.config)
    model_config = TransformerConfig(num_layers=1, embedding_dim=8, num_heads=2, feedforward_dim=16, max_length=64, dropout=0.2)
    model = BindingTransformer(len(tokenizer.tokens), model_config, {"answer": HeadConfig(1, 3)})
    def make_batch(records):
        return collate_records(records, tokenizer, 64)
    def validation():
        yield make_batch(list(dataset))
    summary = train(model, BatchStream(dataset, 4, settings.seed), make_batch, validation,
                    [LossConfig("answer", "answer")], settings, output,
                    {"training": asdict(settings), "model": asdict(model_config)}, tokenizer.state_dict(), resume=resume)
    return model, summary


def test_checkpoint_resume_matches_uninterrupted_training(tmp_path):
    whole, whole_summary = run_tiny(tmp_path / "whole")
    run_tiny(tmp_path / "resumed", max_steps=2)
    with (tmp_path / "resumed" / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps({"step": 3, "event": "train", "loss": 99}) + "\n")
        stream.write('{"event": "train", "step":')
    resumed, resumed_summary = run_tiny(tmp_path / "resumed", resume=tmp_path / "resumed" / "last.pt")
    for name, expected in whole.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[name], expected, rtol=0, atol=0)
    assert whole_summary["examples_processed"] == resumed_summary["examples_processed"] == 12
    assert whole_summary["validation"] == resumed_summary["validation"]
    history = [json.loads(line) for line in (tmp_path / "resumed" / "metrics.jsonl").read_text().splitlines()]
    assert [entry["step"] for entry in history if entry["event"] == "train"] == [1, 2, 3, 4]
    assert (tmp_path / "resumed" / "learning_curves.png").stat().st_size > 0
    assert json.loads((tmp_path / "resumed" / "config_from_step_2.json").read_text())["training"]["max_steps"] == 4
    state = torch.load(tmp_path / "resumed" / "last.pt", weights_only=False)
    assert {"model", "optimizer", "rng", "batch_stream", "tokenizer", "config"} <= state.keys()
    assert state["counters"]["benchmark_steps"] == 3
    with pytest.raises(ValueError, match="exceed"):
        run_tiny(tmp_path / "resumed", resume=tmp_path / "resumed" / "last.pt")


def test_optimizer_learns_a_small_control():
    seed_everything(10, True)
    model = small_model()
    model.train()
    ids = torch.tensor([[1, 2, 3], [1, 4, 5]])
    mask = torch.ones_like(ids, dtype=torch.bool)
    labels = torch.tensor([0, 2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    initial = F.cross_entropy(model(ids, mask)["logits"]["answer"], labels).item()
    for _ in range(30):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(ids, mask)["logits"]["answer"], labels)
        loss.backward()
        optimizer.step()
    assert loss.item() < initial / 5


def test_overlap_audit_and_configuration_errors():
    dataset = VariableBindingDataset(data_config())
    assert audit_datasets(dataset, dataset)["canonical_context_overlap"] == len(dataset)
    with pytest.raises(ValueError, match="divisible"):
        TransformerConfig(embedding_dim=7, num_heads=2)
    with pytest.raises(ValueError, match="one-based"):
        BindingTransformer(10, TransformerConfig(), {"head": HeadConfig(0, 3)})
    with pytest.raises(ValueError):
        LossConfig("a", "t", weight=-1)
    with pytest.raises(ValueError):
        TrainingConfig(max_steps=0)


def test_saved_model_evaluation_entry_point(tmp_path, capsys):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "pilot.yaml")
    config["train_data"]["num_examples"] = 6
    config["validation_data"]["num_examples"] = 6
    config["model"].update(num_layers=1, embedding_dim=8, num_heads=2, feedforward_dim=16)
    config["heads"]["answer"]["layer"] = 1
    config["training"].update(max_steps=2, batch_size=4, device="cpu", cpu_threads=1)
    directory = tmp_path / "pilot"
    summary = run(config, directory)
    data = DatasetConfig.from_dict(config["validation_data"])
    report = evaluate_checkpoint(directory / "last.pt", data, "cpu", 4)
    assert report["metrics"] == summary["validation"]
    assert len(report["checkpoint_sha256"]) == 64
    evaluation_main([
        "--checkpoint", str(directory / "last.pt"), "--data-config", str(root / "configs" / "train_b.yaml"),
        "--device", "cpu", "--num-examples", "6", "--chain-lengths", "4", "5", "6", "--seed", "91",
        "--output", str(tmp_path / "evaluation.json"),
    ])
    saved = json.loads((tmp_path / "evaluation.json").read_text())
    assert {depth: entry["count"] for depth, entry in saved["metrics"]["accuracy_by_depth"].items()} == {"4": 2, "5": 2, "6": 2}
    assert (directory / "provenance_from_step_0.json").exists()
