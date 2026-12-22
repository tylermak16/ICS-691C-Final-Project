from collections import Counter
import copy
from dataclasses import asdict
import json

import pytest
import torch

from compositional_generalization.composition import chernoff_divergence, feature_counts
from compositional_generalization.data import DatasetConfig, VariableBindingDataset, resolve, validate_record
from compositional_generalization.experiment_data import EncodedRecords
from compositional_generalization.experiments import feedback_losses, head_configs
from compositional_generalization.feedback_diagnostics import component_gradients, evaluate_feedback
from compositional_generalization.mechanistic import activation_patching, mean_ablate_heads, projected_head_outputs, query_swap_pairs, terminal_counterfactuals
from compositional_generalization.models.transformer import BindingTransformer, TransformerConfig
from compositional_generalization.shortcut_controls import all_queries, decoy_records, query_sensitivity
from compositional_generalization.study_report import baselines
from compositional_generalization.causal_reuse import select_pairs, interchange
from compositional_generalization.invariance import transform_records
from compositional_generalization.experiment_data import semantic_key
from compositional_generalization.experiment_data import prepare_splits
from compositional_generalization.invariance import run as run_invariance


def settings():
    return DatasetConfig(3, (3,), 317, "balanced", 16, 64, 16, 0.5)


def test_order_and_identity_transformations_preserve_oracle_structure():
    records = list(VariableBindingDataset(settings()))
    for variant in ("binding_order", "identity_renaming"):
        transformed, mapping = transform_records(records, 1122, variant)
        assert transform_records(records, 1122, variant) == (transformed, mapping)
        for original, changed in zip(records, transformed, strict=True):
            validate_record(changed, settings())
            assert len(changed["trajectory"]) == original["chain_length"]
            assert changed["answer"] == mapping[original["answer"]]
            assert changed["query"] == mapping[original["query"]]
            assert len(changed["bindings"]) == len(original["bindings"])
            if variant == "binding_order":
                assert semantic_key(original) == semantic_key(changed)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="frozen-study evaluation CLI requires CUDA")
def test_invariance_export_keeps_split_identity_across_all_conditions(tmp_path):
    manifest = prepare_splits(tmp_path / "data" / "seed11", 11, train_a=6, train_b=9, validation=6, test_per_depth=1)
    config = DatasetConfig.from_dict(manifest["splits"]["test"]["config"])
    encoded = EncodedRecords(list(VariableBindingDataset(config)), config, representation="binding_pairs")
    model_config = TransformerConfig(num_layers=3, embedding_dim=8, num_heads=2, feedforward_dim=16, dropout=0,
                                    input_representation="binding_pairs", embedding_scale=1)
    model = BindingTransformer(len(encoded.tokenizer.tokens), model_config, head_configs())
    for experiment in ("A", "B"):
        for condition in ("final", "repeated", "intermediate"):
            directory = tmp_path / "runs" / f"{experiment}_{condition}_seed11"
            directory.mkdir(parents=True)
            torch.save({"model": model.state_dict(), "config": {"model": asdict(model_config)}, "counters": {"step": 0}}, directory / "last.pt")
    run_invariance(tmp_path, [11])
    for path in (tmp_path / "runs").glob("*/invariance.json"):
        report = json.loads(path.read_text())
        assert report["source_split_sha256"] == manifest["splits"]["test"]["sha256"]
        assert all(result["metrics"]["count"] == 8 for result in report["transformations"].values())
    assert len(list((tmp_path / "runs").glob("*/invariance.json"))) == 6


def test_chernoff_orientation_support_and_empty_features():
    assert chernoff_divergence(Counter(a=2), Counter(a=7), 0.1) == 0
    assert chernoff_divergence(Counter(a=1), Counter(b=1), 0.1) == 1
    assert chernoff_divergence(Counter(), Counter(a=1), 0.1) is None
    first = chernoff_divergence(Counter(a=99, b=1), Counter(a=1), 0.1)
    second = chernoff_divergence(Counter(a=1), Counter(a=99, b=1), 0.1)
    assert first == pytest.approx(1 - 0.99**0.1)
    assert second == pytest.approx(1 - 0.99**0.9)
    assert first != second
    with pytest.raises(ValueError):
        chernoff_divergence(Counter(a=-1), Counter(a=1), 0.1)


def test_structural_features_are_invariant_to_renaming():
    original = VariableBindingDataset(settings())[0]
    renamed = copy.deepcopy(original)
    def rename(value):
        return "renamed_" + value
    renamed["query"] = rename(renamed["query"])
    for key in ("bindings", "trajectory"):
        for binding in renamed[key]:
            binding["variable"] = rename(binding["variable"])
            binding["target"] = rename(binding["target"])
    left, right = feature_counts([original]), feature_counts([renamed])
    assert left["path2"] != right["path2"]
    for key in ("kind_path2", "kind_path3", "structural_path2", "structural_path3", "operations"):
        assert left[key] == right[key]
    assert sum(left["path2"].values()) == 2
    assert sum(left["path3"].values()) == 1


def test_matched_decoys_control_the_depth_eight_basin_shortcut():
    records = decoy_records(settings(), per_depth=3, seed=77)
    assert len(records) == 24
    for record in records:
        assert len(record["bindings"]) == 16
        assert len(resolve(record["bindings"], record["query"])) == record["chain_length"]
        assert record["trajectory"][-1]["target"] == record["answer"]
        values = {resolve(record["bindings"], binding["variable"])[-1]["target"]
                  for binding in record["bindings"]
                  if len(resolve(record["bindings"], binding["variable"])) == record["chain_length"]}
        assert len(values) >= record["matched_chains"]
    baseline = baselines(records, records)
    assert baseline["8"]["largest_attractor_basin_ignores_query"] == 0.5
    assert baseline["8"]["deepest_path_ignores_query"] == 0.5
    assert baseline["8"]["uniform_distinct_context_values_expectation"] == 0.5


def test_sensitivity_has_pair_correctness_and_query_input_control():
    assert query_sensitivity([0, 0, 0], [0, 1, 2], 3)["sensitivity"] == 0
    assert query_sensitivity([0, 1, 2], [0, 1, 2], 3)["different_gold_pair_accuracy"] == 1
    wrong = query_sensitivity([1, 2, 0], [0, 1, 2], 3)
    assert wrong["sensitivity"] == 1
    assert wrong["different_gold_pair_accuracy"] == 0
    record = VariableBindingDataset(settings())[0]
    variants = all_queries([record])
    encoded = EncodedRecords(variants, settings())
    assert len(variants) == 16
    assert all(torch.equal(encoded.inputs[0, :-1], row[:-1]) for row in encoded.inputs)
    for variant in variants:
        assert len(variant["trajectory"]) == variant["chain_length"]


@pytest.mark.parametrize("representation", ["flat", "binding_pairs"])
def test_gradient_diagnostics_and_patching_controls_on_cpu(representation):
    previous_threads = torch.get_num_threads()
    previous_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        records = list(VariableBindingDataset(settings()))
        clean = EncodedRecords(records, settings(), representation=representation)
        corrupted = EncodedRecords(terminal_counterfactuals(records, 19), settings(), representation=representation)
        for record in terminal_counterfactuals(records, 19):
            validate_record(record, settings())
        model = BindingTransformer(len(clean.tokenizer.tokens), TransformerConfig(num_layers=3, embedding_dim=8,
                                   num_heads=2, feedforward_dim=16, max_length=128, dropout=0, embedding_scale=1,
                                   input_representation=representation), head_configs())
        model.eval()
        batch = clean.batch([0, 1, 2], "intermediate")
        diagnostic = component_gradients(model, batch, feedback_losses("intermediate"), "cpu")
        assert all(norm > 0 for norm in diagnostic["component_trunk_norms"].values())
        assert all(-1.00001 <= value <= 1.00001 for value in diagnostic["cosine_to_final"].values())
        assert all(parameter.grad is None for parameter in model.parameters())
        metrics = evaluate_feedback(model, clean.batches(2, "intermediate"), "cpu")
        assert metrics["count"] == 3
        assert all(entry["count"] == 3 for entry in metrics["head_accuracy"].values())
        assert sum(entry["count"] for entry in metrics["shortcut_inconsistent_by_depth"].values()) == (~clean.shortcut_consistent).sum().item()
        patching = activation_patching(model, clean, corrupted, "cpu")
        assert len(patching["interventions"]) == 3 * 3 * 6
        assert len(patching["baseline_pairs"]) == 3
        ablation = mean_ablate_heads(model, clean, clean, "cpu")
        assert len(ablation["head_interventions"]) == 6
        def verify_head_contributions(index, output, contributions):
            reconstructed = contributions.sum(1) + model.layers[index].self_attn.out_proj.bias
            torch.testing.assert_close(output, reconstructed, atol=1e-6, rtol=1e-5)
            return output
        with torch.no_grad(), projected_head_outputs(model, verify_head_contributions):
            model(**clean.batch([0, 1])["model_inputs"])
    finally:
        torch.backends.mha.set_fastpath_enabled(previous_fastpath)
        torch.set_num_threads(previous_threads)


def test_query_swap_pairs_change_query_and_keep_context():
    config = DatasetConfig(96, (3,), 317, "balanced", 16, 64, 16, 0.5)
    records = list(VariableBindingDataset(config))
    clean, corrupt, selection = query_swap_pairs(records, seed=991, maximum=8)
    assert selection["selected_pairs"] > 0
    for original, variant in zip(clean, corrupt, strict=True):
        validate_record(variant, config)
        assert original["bindings"] == variant["bindings"]
        assert original["query"] != variant["query"]
        assert original["answer"] != variant["answer"]
        assert len(variant["trajectory"]) == 3
    for representation in ("flat", "binding_pairs"):
        left = EncodedRecords(clean, config, representation=representation)
        right = EncodedRecords(corrupt, config, representation=representation)
        changed = left.inputs != right.inputs
        assert torch.all(changed.flatten(1).sum(1) == 1)


def test_state_interchange_recipient_targets_and_self_control():
    config = DatasetConfig(96, (3,), 317, "balanced", 16, 64, 16, 0.5)
    records = list(VariableBindingDataset(config))
    previous_threads = torch.get_num_threads()
    previous_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        for layer in (0, 1):
            cases, selection = select_pairs(records, layer, seed=92, maximum=3)
            assert 0 < selection["selected"] <= 3
            for case in cases:
                recipient = records[case["recipient_index"]]
                donor = records[case["changed_state_donor_index"]]
                assert donor["trajectory"][layer]["target"] == case["changed_state"]
                path = resolve(recipient["bindings"], case["changed_state"])
                assert len(path) == 2 - layer
                assert path[-1]["target"] == case["expected_changed_answer"]
                assert case["expected_changed_answer"] not in (case["original_answer"], donor["answer"])
            def encoded(field):
                return EncodedRecords([records[case[field]] for case in cases], config, representation="binding_pairs")
            recipients = encoded("recipient_index")
            model = BindingTransformer(len(recipients.tokenizer.tokens), TransformerConfig(num_layers=3, embedding_dim=8,
                num_heads=2, feedforward_dim=16, max_length=128, dropout=0, embedding_scale=1,
                input_representation="binding_pairs"), head_configs()).eval()
            result = interchange(model, recipients, encoded("changed_state_donor_index"), encoded("same_state_donor_index"), cases, layer, "cpu")
            assert result["self_restoration_exact"]
            assert result["count"] == len(cases)
    finally:
        torch.backends.mha.set_fastpath_enabled(previous_fastpath)
        torch.set_num_threads(previous_threads)
