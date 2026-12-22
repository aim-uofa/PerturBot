import json

import numpy as np
import pytest

from scripts.groundfscore import FAMILIES
from scripts.groundfscore import collect_predictions
from scripts.groundfscore import demo_predictions
from scripts.groundfscore import evaluate
from scripts.groundfscore import main
from scripts.groundfscore import score_family
from scripts.groundfscore import score_predictions


def test_full_chunk_projection_and_clipping_after_mean():
    base = np.zeros((2, 2, 1))
    expert = np.ones_like(base)
    delta = np.array([[[0], [1]], [[1], [0]]])
    causal = np.array([[[50], [2]], [[-1], [50]]])
    result = score_family(base, base, causal, expert, expert + delta)
    assert result["S"] == 0.5
    assert result["GF"] == pytest.approx(2 / 3)
    assert result["GF_full"] == 0
    assert score_family(base, base, base, expert, expert + delta)["GF"] == 0
    assert score_family(base, expert, base, expert, expert + delta)["GF"] == 0


def test_overshoot_and_clipping_after_mean():
    base = np.zeros((2, 1, 1))
    expert = np.ones_like(base)
    null = np.array([0, 1.5])[:, None, None]
    causal = np.array([1, 2.5])[:, None, None]
    result = score_family(base, null, causal, expert, 2 * expert)
    assert result["R"] == 0.75
    assert result["S"] == 1
    assert result["GF"] == pytest.approx(0.4)
    assert result["S_full"] == result["GF_full"] == 0.25


def test_medians_and_null_population():
    expert = np.array([0, 10, 10, 10, 10])[:, None, None]
    delta = np.array([0.9, 1, 5, 5, 5])[:, None, None]
    base = np.zeros_like(expert)
    null = base.copy()
    null[0] = 1
    causal = delta.copy()
    causal[0] = -100  # Below-threshold reference: neither causal term should use this prediction.
    result = score_family(base, null, causal, expert, expert + delta)
    assert result["R"] == pytest.approx(0.2)
    assert result["causal_kept"] == 4
    assert result["S"] == result["S_full"] == pytest.approx(1)


def test_invalid_probes_fail_closed():
    a = np.ones((2, 2, 1))
    with pytest.raises(ValueError, match="Zero median"):
        score_family(a, a, a, a * 0, a)
    with pytest.raises(ValueError, match="nonzero causal"):
        score_family(a, a, a, a, a)
    for bad in (a[:1], a * np.nan):
        with pytest.raises(ValueError, match="matching finite"):
            score_family(a, bad, a, a, 2 * a)
    with pytest.raises(ValueError, match="real numeric"):
        score_family(a, a + 1j, a, a, 2 * a)
    data = demo_predictions()
    del data["L_expert"]
    with pytest.raises(ValueError, match="L_expert"):
        score_predictions(data)


def test_demo_and_numpy_replay(tmp_path, capsys):
    path = str(tmp_path / "example.npz")
    main(["--demo", "--save-predictions", path])
    result = json.loads(capsys.readouterr().out)
    assert result["synthetic"] is True
    assert result["V"]["GF"] == result["V"]["GF_full"] == 1
    assert result["L"]["GF"] == pytest.approx(6 / 7)
    assert result["L"]["GF_full"] == 0.75
    assert result["A"]["GF"] == result["A"]["GF_full"] == 0
    assert result["mean_GF"] == pytest.approx(13 / 21)
    assert result["mean_GF_full"] == pytest.approx(7 / 12)
    main(["--predictions", path])
    assert json.loads(capsys.readouterr().out) == result
    with pytest.raises(SystemExit):
        main(["--demo", "--save-predictions", path])
    with pytest.raises(SystemExit):
        main(["--predictions", path, "--seed", "42"])


def test_paired_flow_noise_and_dropped_padding(tmp_path):
    class ProbePolicy:
        def infer_normalized(self, observation, *, noise):
            draws.append(noise)
            out = noise.copy()
            out[:, :14] += observation
            out[:, 14:] = np.nan  # not robot coordinates
            return out

    draws = []
    expert = np.ones((16, 14))
    case = {"base": 0, "expert": expert}
    for key in FAMILIES:
        case[key] = {"null": 0, "causal": 1, "expert": 2 * expert}
    result = evaluate(ProbePolicy(), [case, case], seed=42)
    assert result["mean_GF"] == pytest.approx(1)
    assert result["mean_GF_full"] == pytest.approx(1)
    assert result["seed"] == 42
    assert len(draws) == 14
    assert all(draw is draws[0] for draw in draws[:7])
    assert all(draw is draws[7] for draw in draws[7:])
    assert not np.array_equal(draws[0], draws[7])
    path = tmp_path / "checkpoint.npz"
    np.savez_compressed(path, **collect_predictions(ProbePolicy(), [case, case], seed=42))
    with np.load(path, allow_pickle=False) as data:
        assert data["base"].shape == (2, 16, 14)
        assert score_predictions(data) == result


def test_model_space_does_not_apply_robot_transforms(monkeypatch):
    from types import SimpleNamespace

    import jax

    from openpi.policies import policy

    monkeypatch.setattr(policy.nnx_utils, "module_jit", lambda fn: fn)
    model = SimpleNamespace(sample_actions=lambda rng, obs, *, noise: noise)
    agent = policy.Policy(
        model, rng=jax.random.key(3), output_transforms=[lambda data: {"actions": data["actions"] + 5}]
    )
    noise = np.ones((16, 32), dtype=np.float32)
    obs = {"image": {}, "image_mask": {}, "state": np.zeros(32, dtype=np.float32)}
    np.testing.assert_array_equal(agent.infer_normalized(obs, noise=noise), noise)
    np.testing.assert_array_equal(agent.infer(obs, noise=noise)["actions"], noise + 5)
