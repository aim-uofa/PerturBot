import numpy as np
import pytest

from scripts.groundfscore import FAMILIES
from scripts.groundfscore import evaluate
from scripts.groundfscore import score_family


def test_full_chunk_projection_and_clipping_after_mean():
    base = np.zeros((2, 2, 1))
    expert = np.ones_like(base)
    delta = np.array([[[0], [1]], [[1], [0]]])
    causal = np.array([[[50], [2]], [[-1], [50]]])
    result = score_family(base, base, causal, expert, expert + delta)
    assert result["S"] == 0.5
    assert result["GF"] == pytest.approx(2 / 3)
    assert score_family(base, base, base, expert, expert + delta)["GF"] == 0
    assert score_family(base, expert, base, expert, expert + delta)["GF"] == 0


def test_medians_and_null_population():
    expert = np.array([0, 10, 10, 10, 10])[:, None, None]
    delta = np.array([0.9, 1, 5, 5, 5])[:, None, None]
    base = np.zeros_like(expert)
    null = base.copy()
    null[0] = 1
    result = score_family(base, null, delta, expert, expert + delta)
    assert result["R"] == pytest.approx(0.2)
    assert result["causal_kept"] == 4
    assert result["S"] == pytest.approx(1)


def test_invalid_probes_fail_closed():
    a = np.ones((2, 2, 1))
    with pytest.raises(ValueError, match="Zero median"):
        score_family(a, a, a, a * 0, a)
    with pytest.raises(ValueError, match="nonzero causal"):
        score_family(a, a, a, a, a)
    for bad in (a[:1], a * np.nan):
        with pytest.raises(ValueError, match="matching finite"):
            score_family(a, bad, a, a, 2 * a)


def test_paired_flow_noise_and_dropped_padding():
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
    result = evaluate(ProbePolicy(), [case, case])
    assert result["mean_GF"] == pytest.approx(1)
    assert len(draws) == 14
    assert all(draw is draws[0] for draw in draws[:7])
    assert all(draw is draws[7] for draw in draws[7:])
    assert not np.array_equal(draws[0], draws[7])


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
