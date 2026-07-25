import json

import pytest
import torch
import torch.nn.functional as F

from imc_challenge.qat import QATConfig, QATWrapper, wrap_qat_model
from imc_challenge.range_calibration import (
    calibrate_model_gain_shifts,
    choose_gain_shift,
    coordinate_global_replay,
    greedy_global_replay,
)


def test_gradient_projected_range_can_differ_from_local_mse():
    clean = torch.tensor([[1.0, 0.0]])
    candidates = {
        -1: torch.tensor([[0.8, 0.0]]),
        0: torch.tensor([[1.0, 0.3]]),
    }
    grad = torch.tensor([[1.0, 0.01]])

    choice = choose_gain_shift(
        clean,
        candidates,
        grad,
        saturation={-1: 0.0, 0: 0.0},
    )

    assert choice.gain_shift == 0
    assert choice.local_mse > 0.02


def test_gradient_weighted_range_does_not_cancel_opposite_element_errors():
    clean = torch.zeros(1, 2)
    candidates = {
        0: torch.tensor([[1.0, -1.0]]),
        1: torch.tensor([[0.1, 0.1]]),
    }

    choice = choose_gain_shift(
        clean,
        candidates,
        grad=torch.ones_like(clean),
        saturation={0: 0.0, 1: 0.0},
    )

    assert choice.gain_shift == 1


def test_saturation_penalty_can_change_range_choice():
    clean = torch.tensor([[1.0, 0.0]])
    candidates = {
        0: torch.tensor([[1.0, 0.1]]),
        1: torch.tensor([[1.0, 0.0]]),
    }
    grad = torch.ones_like(clean)

    unpenalized = choose_gain_shift(
        clean,
        candidates,
        grad,
        saturation={0: 0.0, 1: 0.5},
        saturation_weight=0.0,
    )
    penalized = choose_gain_shift(
        clean,
        candidates,
        grad,
        saturation={0: 0.0, 1: 0.5},
        saturation_weight=1.0,
    )

    assert unpenalized.gain_shift == 1
    assert penalized.gain_shift == 0


def test_reconstruction_penalty_prevents_insensitive_channel_collapse():
    clean = torch.tensor([[1.0, 1.0]])
    candidates = {
        0: torch.tensor([[0.0, 1.0]]),
        1: torch.tensor([[1.0, 0.9]]),
    }
    grad = torch.tensor([[0.0, 1.0]])

    task_only = choose_gain_shift(
        clean,
        candidates,
        grad,
        saturation={0: 0.0, 1: 0.0},
    )
    hybrid = choose_gain_shift(
        clean,
        candidates,
        grad,
        saturation={0: 0.0, 1: 0.0},
        reconstruction_weight=1.0,
    )

    assert task_only.gain_shift == 0
    assert hybrid.gain_shift == 1
    assert hybrid.local_nmse < task_only.local_nmse


def test_candidate_span_score_is_invariant_to_gradient_scale():
    clean = torch.tensor([[1.0]])
    candidates = {
        0: torch.tensor([[1.2]]),
        1: torch.tensor([[1.0]]),
        2: torch.tensor([[1.1]]),
    }
    saturation = {0: 0.0, 1: 0.6, 2: 1.0}

    normalized_small = choose_gain_shift(
        clean,
        candidates,
        grad=torch.tensor([[0.01]]),
        saturation=saturation,
        score_normalization="candidate_span",
    )
    normalized_large = choose_gain_shift(
        clean,
        candidates,
        grad=torch.tensor([[100.0]]),
        saturation=saturation,
        score_normalization="candidate_span",
    )
    raw_small = choose_gain_shift(
        clean,
        candidates,
        grad=torch.tensor([[0.01]]),
        saturation=saturation,
    )
    raw_large = choose_gain_shift(
        clean,
        candidates,
        grad=torch.tensor([[100.0]]),
        saturation=saturation,
    )

    assert normalized_small.gain_shift == normalized_large.gain_shift == 1
    assert raw_small.gain_shift == 0
    assert raw_large.gain_shift == 1


def test_zero_projected_weight_produces_local_reconstruction_baseline():
    clean = torch.tensor([[1.0, 0.0]])
    candidates = {
        -1: torch.tensor([[0.8, 0.0]]),
        0: torch.tensor([[1.0, 0.3]]),
    }

    choice = choose_gain_shift(
        clean,
        candidates,
        grad=torch.tensor([[1.0, 0.01]]),
        saturation={-1: 0.0, 0: 0.0},
        projected_weight=0.0,
        reconstruction_weight=1.0,
    )

    assert choice.gain_shift == -1


def test_feasible_projected_rejects_projected_winner_outside_saturation_budget():
    clean = torch.ones(1, 2)
    candidates = {
        0: torch.tensor([[1.1, 1.0]]),
        1: torch.tensor([[1.0, 1.01]]),
    }

    choice = choose_gain_shift(
        clean,
        candidates,
        grad=torch.tensor([[0.01, 1.0]]),
        saturation={0: 0.02, 1: 0.0},
        selection_mode="feasible_projected",
        local_nmse_budget=0.01,
        saturation_budget=0.001,
    )

    assert choice.gain_shift == 1
    assert choice.feasible is True
    assert choice.constraint_violation == 0.0


def test_feasible_projected_uses_projected_error_within_feasible_set():
    clean = torch.ones(1, 2)
    candidates = {
        1: torch.tensor([[1.0, 1.03]]),
        2: torch.tensor([[1.02, 1.0]]),
    }

    choice = choose_gain_shift(
        clean,
        candidates,
        grad=torch.ones_like(clean),
        saturation={1: 0.0, 2: 0.0},
        selection_mode="feasible_projected",
        local_nmse_budget=0.01,
        saturation_budget=0.001,
    )

    assert choice.gain_shift == 2
    assert choice.feasible is True


def test_feasible_projected_minimizes_worst_violation_when_none_are_feasible():
    clean = torch.ones(1, 2)
    candidates = {
        0: torch.tensor([[1.2, 1.0]]),
        1: torch.tensor([[1.0, 1.16]]),
    }

    choice = choose_gain_shift(
        clean,
        candidates,
        grad=torch.tensor([[0.001, 1.0]]),
        saturation={0: 0.004, 1: 0.002},
        selection_mode="feasible_projected",
        local_nmse_budget=0.01,
        saturation_budget=0.001,
    )

    assert choice.gain_shift == 1
    assert choice.feasible is False
    assert choice.constraint_violation == pytest.approx(1.0)


def test_global_replay_accepts_improvement_and_restores_rejected_proposal():
    state = {}

    result = greedy_global_replay(
        {"x": 0, "y": 0},
        {"x": 1, "y": 1},
        apply_shift=lambda name, shift: state.__setitem__(name, shift),
        evaluate_loss=lambda: float((state["x"] - 1) ** 2 + 2 * state["y"] ** 2),
    )

    assert result.selected_shifts == {"x": 1, "y": 0}
    assert state == result.selected_shifts
    assert result.initial_loss == 1.0
    assert result.final_loss == 0.0
    assert result.evaluations == 3
    assert [row["accepted"] for row in result.history] == [True, False]
    assert all(row["loss_after"] <= row["loss_before"] for row in result.history)


def test_global_replay_skips_noop_and_respects_minimum_improvement():
    state = {}

    result = greedy_global_replay(
        {"x": 0, "y": 0},
        {"x": 0, "y": 1},
        apply_shift=lambda name, shift: state.__setitem__(name, shift),
        evaluate_loss=lambda: 1.0 - 0.05 * state["y"],
        min_improvement=0.1,
    )

    assert result.selected_shifts == {"x": 0, "y": 0}
    assert result.evaluations == 2
    assert result.history[0]["trial_evaluated"] is False
    assert result.history[1]["accepted"] is False


def test_single_proposal_global_replay_respects_guard_acceptance():
    state = {}

    result = greedy_global_replay(
        {"x": 0},
        {"x": 1},
        apply_shift=lambda name, shift: state.__setitem__(name, shift),
        evaluate_loss=lambda: float((state["x"] - 1) ** 2),
        evaluate_guard_loss=lambda: float(state["x"] ** 2),
    )

    assert result.selected_shifts == {"x": 0}
    assert result.initial_guard_loss == 0.0
    assert result.final_guard_loss == 0.0
    assert result.guard_evaluations == 2
    assert result.history[0]["search_improved"] is True
    assert result.history[0]["guard_accepted"] is False


def test_global_replay_restores_state_before_rejecting_nonfinite_loss():
    state = {}

    with pytest.raises(ValueError, match="finite"):
        greedy_global_replay(
            {"x": 0},
            {"x": 1},
            apply_shift=lambda name, shift: state.__setitem__(name, shift),
            evaluate_loss=lambda: 0.0 if state["x"] == 0 else float("nan"),
        )

    assert state == {"x": 0}


def test_global_replay_rejects_negative_minimum_improvement():
    with pytest.raises(ValueError, match="nonnegative"):
        greedy_global_replay(
            {"x": 0},
            {"x": 1},
            apply_shift=lambda *_: None,
            evaluate_loss=lambda: 0.0,
            min_improvement=-0.1,
        )


def test_coordinate_global_replay_checks_every_hardware_candidate():
    state = {}

    result = coordinate_global_replay(
        {"x": 0},
        {"x": (-1, 0, 1)},
        apply_shift=lambda name, shift: state.__setitem__(name, shift),
        evaluate_loss=lambda: float((state["x"] + 1) ** 2),
        max_sweeps=1,
    )

    assert result.selected_shifts == {"x": -1}
    assert state == result.selected_shifts
    assert result.initial_loss == 1.0
    assert result.final_loss == 0.0
    assert result.evaluations == 3
    assert result.sweeps == 1
    assert result.converged is False
    assert dict(result.history[0]["candidate_losses"]) == {
        -1: 0.0,
        0: 1.0,
        1: 4.0,
    }


def test_coordinate_global_replay_revisits_interacting_layers():
    state = {}
    losses = {
        (0, 0): 3.0,
        (1, 0): 4.0,
        (0, 1): 2.0,
        (1, 1): 0.0,
    }

    result = coordinate_global_replay(
        {"x": 0, "y": 0},
        {"x": (0, 1), "y": (0, 1)},
        apply_shift=lambda name, shift: state.__setitem__(name, shift),
        evaluate_loss=lambda: losses[(state["x"], state["y"])],
        max_sweeps=3,
    )

    assert result.selected_shifts == {"x": 1, "y": 1}
    assert result.final_loss == 0.0
    assert result.sweeps == 3
    assert result.converged is True
    accepted = [row for row in result.history if row["accepted"]]
    assert [(row["sweep"], row["layer_name"]) for row in accepted] == [
        (0, "y"),
        (1, "x"),
    ]
    assert all(row["loss_after"] <= row["loss_before"] for row in result.history)


def test_coordinate_global_replay_guard_rejects_search_only_improvement():
    state = {}

    result = coordinate_global_replay(
        {"x": 0},
        {"x": (0, 1)},
        apply_shift=lambda name, shift: state.__setitem__(name, shift),
        evaluate_loss=lambda: float((state["x"] - 1) ** 2),
        evaluate_guard_loss=lambda: float(state["x"] ** 2),
    )

    assert result.selected_shifts == {"x": 0}
    assert state == result.selected_shifts
    assert result.initial_loss == 1.0
    assert result.final_loss == 1.0
    assert result.initial_guard_loss == 0.0
    assert result.final_guard_loss == 0.0
    assert result.guard_evaluations == 2
    assert result.history[0]["search_improved"] is True
    assert result.history[0]["guard_accepted"] is False
    assert result.history[0]["accepted"] is False


def test_coordinate_global_replay_guard_accepts_joint_improvement():
    state = {}

    result = coordinate_global_replay(
        {"x": 0},
        {"x": (0, 1)},
        apply_shift=lambda name, shift: state.__setitem__(name, shift),
        evaluate_loss=lambda: float((state["x"] - 1) ** 2),
        evaluate_guard_loss=lambda: float((state["x"] - 1) ** 2),
    )

    assert result.selected_shifts == {"x": 1}
    assert result.final_loss == 0.0
    assert result.final_guard_loss == 0.0
    assert result.history[0]["guard_accepted"] is True
    assert result.history[0]["accepted"] is True


def test_coordinate_global_replay_validates_sweep_budget_and_candidates():
    with pytest.raises(ValueError, match="max_sweeps"):
        coordinate_global_replay(
            {"x": 0},
            {"x": (0, 1)},
            apply_shift=lambda *_: None,
            evaluate_loss=lambda: 0.0,
            max_sweeps=0,
        )

    with pytest.raises(ValueError, match="baseline"):
        coordinate_global_replay(
            {"x": 0},
            {"x": (1, 2)},
            apply_shift=lambda *_: None,
            evaluate_loss=lambda: 0.0,
        )


def test_model_calibration_streams_scores_and_applies_per_layer_shifts():
    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(4, 4, bias=False)
            self.fc2 = torch.nn.Linear(4, 3, bias=False)

        def forward(self, x):
            return self.fc2(torch.tanh(self.fc1(x)))

    hardware = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        generic_implementation="vectorized",
        input_bits=8,
        weight_bits=8,
        adc_bits=3,
        adc_mode="fixed",
        adc_clip=0.5,
        tile_rows=2,
        fast_ops=False,
        seed=13,
    )
    clean = QATConfig(
        backend="fake",
        input_bits=8,
        weight_bits=8,
        fast_ops=False,
    )
    model = wrap_qat_model(ToyModel(), hardware)
    original_configs = {
        module.layer_name: module.config
        for module in model.modules()
        if isinstance(module, QATWrapper)
    }
    batches = [
        (torch.randn(5, 4), torch.tensor([0, 1, 2, 0, 1])),
        (torch.randn(3, 4), torch.tensor([2, 1, 0])),
    ]

    rows = calibrate_model_gain_shifts(
        model,
        batches,
        loss_closure=lambda active_model, batch: F.cross_entropy(
            active_model(batch[0]), batch[1]
        ),
        clean_config=clean,
        hardware_config=hardware,
        gain_shifts=(-1, 0, 1),
        saturation_weight=0.5,
        observer_max_samples=128,
        selection_mode="feasible_projected",
        local_nmse_budget=1.0,
        saturation_budget=1.0,
    )

    assert len(rows) == 6
    for layer_name in ("fc1", "fc2"):
        layer_rows = [row for row in rows if row["layer_name"] == layer_name]
        assert sum(bool(row["selected"]) for row in layer_rows) == 1
        assert {int(row["gain_shift"]) for row in layer_rows} == {-1, 0, 1}
        assert all(int(row["num_examples"]) == 8 for row in layer_rows)
        assert all(int(row["num_adc_values"]) > 0 for row in layer_rows)
        assert all("feasible" in row for row in layer_rows)
        assert all("constraint_violation" in row for row in layer_rows)
        selected = next(row for row in layer_rows if row["selected"])
        wrapper = dict(model.named_modules())[layer_name]
        assert isinstance(wrapper, QATWrapper)
        assert wrapper.get_adc_gain_shift() == int(selected["gain_shift"])
        assert wrapper.config == original_configs[layer_name]


def test_model_calibration_accepts_mapped_hardware_k_ranges():
    hardware = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        generic_implementation="vectorized",
        input_bits=8,
        weight_bits=8,
        linear_input_granularity="static",
        adc_bits=3,
        adc_mode="fixed",
        adc_hardware_k=4.0,
        adc_range_model="mapped",
        tile_rows=2,
        fast_ops=False,
    )
    clean = QATConfig(
        backend="fake",
        input_bits=8,
        weight_bits=8,
        linear_input_granularity="static",
        fast_ops=False,
    )
    model = wrap_qat_model(
        torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False)),
        hardware,
    )
    wrapper = next(
        module for module in model.modules() if isinstance(module, QATWrapper)
    )
    wrapper._input_range.fill_(1.0)
    batch = (torch.ones(2, 2), torch.tensor([0, 1]))

    rows = calibrate_model_gain_shifts(
        model,
        [batch],
        loss_closure=lambda active_model, item: F.cross_entropy(
            active_model(item[0]), item[1]
        ),
        clean_config=clean,
        hardware_config=hardware,
        gain_shifts=(0, 1),
    )

    assert len(rows) == 2
    assert sum(bool(row["selected"]) for row in rows) == 1


def test_model_global_replay_records_monotonic_full_graph_trials():
    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(3, 3, bias=False)
            self.fc2 = torch.nn.Linear(3, 2, bias=False)

        def forward(self, x):
            return self.fc2(torch.tanh(self.fc1(x)))

    hardware = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        generic_implementation="vectorized",
        input_bits=8,
        weight_bits=8,
        adc_bits=3,
        adc_mode="fixed",
        adc_clip=0.5,
        tile_rows=2,
        fast_ops=False,
        seed=19,
    )
    clean = QATConfig(
        backend="fake",
        input_bits=8,
        weight_bits=8,
        fast_ops=False,
    )
    model = wrap_qat_model(ToyModel(), hardware)
    batches = [
        (torch.randn(4, 3), torch.tensor([0, 1, 0, 1])),
        (torch.randn(3, 3), torch.tensor([1, 0, 1])),
    ]

    rows = calibrate_model_gain_shifts(
        model,
        batches,
        loss_closure=lambda active_model, batch: F.cross_entropy(
            active_model(batch[0]), batch[1]
        ),
        clean_config=clean,
        hardware_config=hardware,
        gain_shifts=(-1, 0, 1),
        projected_weight=1.0,
        saturation_weight=1.0,
        reconstruction_weight=1.0,
        score_normalization="candidate_span",
        selection_mode="global_replay",
        global_min_improvement=0.0,
    )

    assert len(rows) == 6
    for layer_name in ("fc1", "fc2"):
        layer_rows = [row for row in rows if row["layer_name"] == layer_name]
        selected = next(row for row in layer_rows if row["selected"])
        assert int(selected["gain_shift"]) == int(
            selected["global_selected_gain_shift"]
        )
        assert float(selected["global_loss_after"]) <= float(
            selected["global_loss_before"]
        )
        if selected["global_proposal_accepted"]:
            assert float(selected["global_trial_loss"]) < float(
                selected["global_loss_before"]
            )
        assert int(selected["global_replay_evaluations"]) >= 1
        assert float(selected["global_replay_seconds"]) >= 0.0


def test_model_global_replay_uses_separate_global_loss_closure():
    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(3, 2, bias=False)

        def forward(self, x):
            return self.fc(x)

    hardware = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        generic_implementation="vectorized",
        input_bits=8,
        weight_bits=8,
        adc_bits=3,
        adc_mode="fixed",
        adc_clip=0.5,
        tile_rows=2,
        fast_ops=False,
    )
    clean = QATConfig(
        backend="fake",
        input_bits=8,
        weight_bits=8,
        fast_ops=False,
    )
    model = wrap_qat_model(ToyModel(), hardware)
    batches = [(torch.randn(4, 3), torch.tensor([0, 1, 0, 1]))]
    calls = {"local": 0, "global": 0}

    def local_loss(active_model, batch):
        calls["local"] += 1
        return F.cross_entropy(active_model(batch[0]), batch[1])

    def global_loss(active_model, batch):
        calls["global"] += 1
        return F.cross_entropy(active_model(batch[0]), batch[1])

    rows = calibrate_model_gain_shifts(
        model,
        batches,
        loss_closure=local_loss,
        global_loss_closure=global_loss,
        clean_config=clean,
        hardware_config=hardware,
        gain_shifts=(-1, 0, 1),
        projected_weight=1.0,
        saturation_weight=1.0,
        reconstruction_weight=1.0,
        score_normalization="candidate_span",
        selection_mode="global_replay",
    )

    evaluations = int(rows[0]["global_replay_evaluations"])
    assert calls["local"] == len(batches)
    assert calls["global"] == evaluations * len(batches)


def test_model_coordinate_global_replay_records_candidate_complete_audit():
    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(3, 2, bias=False)

        def forward(self, x):
            return self.fc(x)

    hardware = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        generic_implementation="vectorized",
        input_bits=8,
        weight_bits=8,
        adc_bits=3,
        adc_mode="fixed",
        adc_clip=0.5,
        tile_rows=2,
        fast_ops=False,
    )
    clean = QATConfig(
        backend="fake",
        input_bits=8,
        weight_bits=8,
        fast_ops=False,
    )
    model = wrap_qat_model(ToyModel(), hardware)
    batches = [(torch.randn(4, 3), torch.tensor([0, 1, 0, 1]))]

    rows = calibrate_model_gain_shifts(
        model,
        batches,
        loss_closure=lambda active_model, batch: F.cross_entropy(
            active_model(batch[0]), batch[1]
        ),
        clean_config=clean,
        hardware_config=hardware,
        gain_shifts=(-1, 0, 1),
        selection_mode="global_replay",
        global_search="coordinate",
        global_max_sweeps=1,
    )

    selected = next(row for row in rows if row["selected"])
    history = json.loads(str(selected["global_history_json"]))
    assert selected["global_search"] == "coordinate"
    assert int(selected["global_sweeps"]) == 1
    assert int(selected["global_replay_evaluations"]) == 3
    assert len(history) == 1
    assert len(history[0]["candidate_losses"]) == 3
    assert int(selected["global_selected_gain_shift"]) == int(selected["gain_shift"])


def test_model_global_replay_uses_disjoint_search_and_guard_batches():
    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(3, 2, bias=False)

        def forward(self, x):
            return self.fc(x)

    hardware = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        generic_implementation="vectorized",
        input_bits=8,
        weight_bits=8,
        adc_bits=3,
        adc_mode="fixed",
        adc_clip=0.5,
        tile_rows=2,
        fast_ops=False,
    )
    clean = QATConfig(backend="fake", input_bits=8, weight_bits=8, fast_ops=False)
    model = wrap_qat_model(ToyModel(), hardware)
    batches = [
        (torch.randn(4, 3), torch.tensor([0, 1, 0, 1])),
        (torch.randn(4, 3), torch.tensor([1, 0, 1, 0])),
    ]
    global_calls = {id(batch): 0 for batch in batches}

    def task_loss(active_model, batch):
        return F.cross_entropy(active_model(batch[0]), batch[1])

    def counted_global_loss(active_model, batch):
        global_calls[id(batch)] += 1
        return task_loss(active_model, batch)

    rows = calibrate_model_gain_shifts(
        model,
        batches,
        loss_closure=task_loss,
        global_loss_closure=counted_global_loss,
        clean_config=clean,
        hardware_config=hardware,
        gain_shifts=(-1, 0, 1),
        selection_mode="global_replay",
        global_search="coordinate",
        global_guard_batches=1,
    )

    selected = next(row for row in rows if row["selected"])
    assert int(selected["global_guard_batches"]) == 1
    assert int(selected["global_guard_evaluations"]) >= 1
    assert all(count > 0 for count in global_calls.values())
    assert int(selected["global_search_batches"]) == 1


def test_model_coordinate_global_replay_can_anchor_checkpoint_configuration():
    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(3, 2, bias=False)

        def forward(self, x):
            return self.fc(x)

    hardware = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        generic_implementation="vectorized",
        input_bits=8,
        weight_bits=8,
        adc_bits=3,
        adc_mode="fixed",
        adc_clip=0.5,
        tile_rows=2,
        fast_ops=False,
    )
    clean = QATConfig(backend="fake", input_bits=8, weight_bits=8, fast_ops=False)
    model = wrap_qat_model(ToyModel(), hardware)
    wrapper = next(
        module for module in model.modules() if isinstance(module, QATWrapper)
    )
    wrapper.set_adc_gain_shift(1)
    batch = (torch.randn(4, 3), torch.tensor([0, 1, 0, 1]))

    def task_loss(active_model, item):
        return F.cross_entropy(active_model(item[0]), item[1])

    def checkpoint_distance(active_model, item):
        anchor = next(
            module
            for module in active_model.modules()
            if isinstance(module, QATWrapper)
        )
        return active_model(item[0]).sum() * 0.0 + float(
            (anchor.get_adc_gain_shift() - 1) ** 2
        )

    rows = calibrate_model_gain_shifts(
        model,
        [batch],
        loss_closure=task_loss,
        global_loss_closure=checkpoint_distance,
        clean_config=clean,
        hardware_config=hardware,
        gain_shifts=(-1, 0, 1),
        selection_mode="global_replay",
        global_search="coordinate",
        global_baseline="checkpoint",
    )

    selected = next(row for row in rows if row["selected"])
    assert selected["global_baseline_source"] == "checkpoint"
    assert int(selected["global_baseline_gain_shift"]) == 1
    assert int(selected["gain_shift"]) == 1
    assert float(selected["global_initial_loss"]) == 0.0


def test_model_checkpoint_global_baseline_must_be_a_hardware_candidate():
    hardware = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        input_bits=8,
        weight_bits=8,
        adc_bits=3,
        adc_mode="fixed",
        adc_clip=0.5,
        tile_rows=2,
        fast_ops=False,
    )
    clean = QATConfig(backend="fake", input_bits=8, weight_bits=8, fast_ops=False)
    model = wrap_qat_model(torch.nn.Sequential(torch.nn.Linear(2, 2)), hardware)
    wrapper = next(
        module for module in model.modules() if isinstance(module, QATWrapper)
    )
    wrapper.set_adc_gain_shift(3)
    batch = (torch.ones(1, 2), torch.tensor([0]))

    with pytest.raises(ValueError, match="checkpoint.*candidate"):
        calibrate_model_gain_shifts(
            model,
            [batch],
            loss_closure=lambda active_model, item: active_model(item[0]).sum(),
            clean_config=clean,
            hardware_config=hardware,
            gain_shifts=(-1, 0, 1),
            selection_mode="global_replay",
            global_search="coordinate",
            global_baseline="checkpoint",
        )


def test_model_calibration_rejects_dynamic_or_jia_adc_ranges():
    model = wrap_qat_model(
        torch.nn.Sequential(torch.nn.Linear(2, 2)),
        QATConfig(backend="aimc", adc_bits=4),
    )
    batch = [(torch.ones(1, 2), torch.tensor([0]))]

    for hardware in (
        QATConfig(backend="aimc", adc_bits=4, adc_mode="dynamic"),
        QATConfig(
            backend="aimc",
            aimc_datapath="jia_bpbs",
            adc_bits=4,
            adc_mode="fixed",
            adc_clip=1.0,
        ),
    ):
        try:
            calibrate_model_gain_shifts(
                model,
                batch,
                loss_closure=lambda active_model, item: active_model(item[0]).sum(),
                clean_config=QATConfig(backend="fake"),
                hardware_config=hardware,
                gain_shifts=(0,),
            )
        except ValueError as exc:
            assert "generic" in str(exc) or "fixed" in str(exc)
        else:
            raise AssertionError("unsupported range calibration must fail closed")
