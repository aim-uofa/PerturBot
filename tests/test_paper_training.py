"""Offline regression tests for the JAX Appendix C recipe."""

import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from openpi import transforms
from openpi.models import gemma
from openpi.models import model
from openpi.models import pi0
from openpi.models import pi0_config
from openpi.models import siglip
from openpi.models import tokenizer
from openpi.shared import nnx_utils
from openpi.training import config
from openpi.training import optimizer
from openpi.training import sharding


def test_table9_recipe():
    recipe = config.get_config("pi05_piperx_paper")
    assert recipe.model.pi05
    assert recipe.model.discrete_state_input
    assert recipe.model.dtype == "bfloat16"
    assert recipe.model.num_noise_samples == 4
    assert recipe.val_num_diffusion_steps == 10
    assert recipe.batch_size == 256
    assert recipe.fsdp_devices == 8
    assert recipe.data.extra_delta_transform
    assert recipe.val_action_dim == 14
    obs, actions = recipe.model.inputs_spec(batch_size=recipe.batch_size)
    assert actions.shape == (256, 16, 32)
    assert tuple(obs.images) == model.IMAGE_KEYS
    assert all(image.shape == (256, 224, 224, 3) for image in obs.images.values())
    abstract = nnx.eval_shape(recipe.model.create, jax.random.key(0))
    assert (
        nnx.state(abstract, recipe.trainable_filter).flat_state().keys()
        == nnx.state(abstract, nnx.Param).flat_state().keys()
    )

    schedule = recipe.lr_schedule.create()
    for step in (0, 1, 999, 1000, recipe.num_train_steps):
        assert schedule(step) == pytest.approx(2e-5)
    assert recipe.optimizer == optimizer.AdamW(b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0, clip_gradient_norm=1.0)
    tx = optimizer.create_optimizer(recipe.optimizer, recipe.lr_schedule)
    reference = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(2e-5, b1=0.9, b2=0.999, eps=1e-8))
    params = jnp.array([1.0, 2.0])
    state, ref_state = tx.init(params), reference.init(params)
    for grad in (jnp.array([6.0, 8.0]), jnp.array([-0.4, 0.2])):
        update, state = tx.update(grad, state, params)
        expected, ref_state = reference.update(grad, ref_state, params)
        np.testing.assert_allclose(update, expected)

    for name in ("pi05_piperx", "pi05_piperx_absolute"):
        legacy = config.get_config(name)
        assert legacy.model.action_horizon == 10
        assert not legacy.model.discrete_state_input
        assert legacy.model.num_noise_samples == 1
        assert legacy.optimizer.b2 == 0.95
        assert legacy.lr_schedule.warmup_steps == 1000


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_invalid_noise_count(count):
    with pytest.raises(ValueError, match="num_noise_samples"):
        pi0_config.Pi0Config(num_noise_samples=count)


def test_paper_state_reaches_prompt_before_padding(monkeypatch):
    # Substitute only the downloaded SentencePiece model.
    class Encoder:
        def encode(self, text, **kwargs):
            return list(text.encode())

    def init(self, max_len):
        self._max_len = max_len
        self._tokenizer = Encoder()

    monkeypatch.setattr(tokenizer.PaligemmaTokenizer, "__init__", init)
    recipe = config.get_config("pi05_piperx_paper")
    transform = transforms.compose(config.ModelTransformFactory()(recipe.model).inputs)
    data = transform({"image": {}, "prompt": "pick", "state": np.linspace(-1, 1, 14)})
    text = bytes(data["tokenized_prompt"][data["tokenized_prompt_mask"]].tolist()).decode()
    assert text.startswith("Task: pick, State: 0 ")
    assert text.endswith(" 255;\nAction: ")
    assert len(text.split("State: ")[1].split(";")[0].split()) == 14
    assert data["state"].shape == (32,)


@pytest.fixture
def tiny_pi05(monkeypatch):
    # Run the real scanned Gemma + SigLIP code, with small widths, vocabulary and image-token count.
    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 32)
    monkeypatch.setattr(
        gemma,
        "get_config",
        lambda _: gemma.Config(width=16, depth=2, mlp_dim=32, num_heads=2, num_kv_heads=1, head_dim=8),
    )
    monkeypatch.setattr(
        siglip,
        "decode_variant",
        lambda _: {"width": 8, "depth": 1, "num_heads": 2, "patch_size": (32, 32), "head_zeroinit": False},
    )
    cfg = dataclasses.replace(config.get_config("pi05_piperx_paper").model, max_token_len=4)
    net = cfg.create(jax.random.key(0))
    # Scratch adaRMS starts with zero gates. Open attention so a detached KV cache would fail the gradient check.
    for path, param in nnx.iter_graph(net):
        if "pre_attention_norm_1" in path and path[-1] == "bias":
            param.value = jnp.ones_like(param.value) * 0.1
    batch_size = max(2, jax.device_count())
    obs = cfg.fake_obs(batch_size)
    obs = obs.replace(tokenized_prompt_mask=jnp.arange(4)[None, :] <= jnp.arange(batch_size)[:, None] % 4)
    return net, obs, cfg.fake_act(batch_size)


def test_multisample_loss_matches_joint_forward(tiny_pi05):
    net, obs, actions = tiny_pi05
    key = jax.random.key(42)
    _, noise_rng, time_rng = jax.random.split(key, 3)
    noise = jax.random.normal(noise_rng, (4, *actions.shape))
    times = jax.random.beta(time_rng, 1.5, 1, (4, len(actions))) * 0.999 + 0.001

    # Independent reference: a joint prefix+suffix pass per draw, without a cache.
    def reference(net, obs, actions, noise, times):
        prefix, mask, ar = net.embed_prefix(obs)

        def loss(eps, t):
            x = t[:, None, None] * eps + (1 - t[:, None, None]) * actions
            suffix, suffix_mask, suffix_ar, cond = net.embed_suffix(obs, x, t)
            valid = jnp.concatenate([mask, suffix_mask], axis=1)
            (_, out), _ = net.PaliGemma.llm(
                [prefix, suffix],
                mask=pi0.make_attn_mask(valid, jnp.concatenate([ar, suffix_ar])),
                positions=jnp.cumsum(valid, axis=1) - 1,
                adarms_cond=[None, cond],
            )
            return jnp.mean(jnp.square(net.action_out_proj(out) - (eps - actions)), axis=-1)

        return jax.vmap(loss)(noise, times).mean(axis=0)

    expected = nnx.jit(reference)(net, obs, actions, noise, times)
    actual = nnx_utils.module_jit(net.compute_loss)(key, obs, actions)
    assert actual.shape == (len(actions), 16)
    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)


def test_multisample_gradients_and_euler_inference(tiny_pi05):
    net, obs, actions = tiny_pi05
    key = jax.random.key(1)

    def loss(net, key, obs, actions):
        return net.compute_loss(key, obs, actions, train=True).mean()

    with sharding.set_mesh(sharding.make_mesh(jax.device_count())):
        gradients = nnx.jit(nnx.grad(loss))(net, key, obs, actions)
    for branch in (gradients.PaliGemma.img, gradients.PaliGemma.llm, gradients.action_out_proj):
        norm = float(optax.global_norm(branch))
        assert np.isfinite(norm)
        assert norm > 0

    # Explicit initial noise must give the same chunk regardless of the key.
    sample = nnx_utils.module_jit(net.sample_actions)
    noise = jax.random.normal(key, actions.shape)
    actual = sample(key, obs, noise=noise)
    expected = sample(jax.random.key(2), obs, noise=noise, num_steps=10)
    assert actual.shape == (len(actions), 16, 32)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_euler_step_count(tiny_pi05, monkeypatch):
    net, obs, actions = tiny_pi05
    # v(t) = t makes the Euler sum from 1 to 0 equal to -(N+1)/(2N).
    monkeypatch.setattr(pi0.Pi0, "_cached_velocity", lambda self, obs, x, t, *args: t[:, None, None])
    sample = nnx_utils.module_jit(net.sample_actions)
    noise = jnp.zeros_like(actions)
    np.testing.assert_allclose(sample(jax.random.key(0), obs, noise=noise), -0.55, atol=1e-6)
    np.testing.assert_allclose(sample(jax.random.key(0), obs, noise=noise, num_steps=2), -0.75, atol=1e-6)
    with pytest.raises(ValueError, match="num_steps"):
        net.sample_actions(jax.random.key(0), obs, num_steps=-1)
    with pytest.raises(ValueError, match="noise shape"):
        sample(jax.random.key(0), obs, noise=noise[:, :10])
