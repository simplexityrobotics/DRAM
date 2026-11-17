"""Streaming DRAM regression tests with small real Gemma layers on CPU."""

import copy
import types
from unittest.mock import patch

import draccus
import pytest
import torch
from draccus.utils import DecodingError
from torch import nn
from transformers import GemmaConfig

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_external_storage import ExternalStorageConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.external_storage import (
    Pi05ExternalMemory,
    Pi05ExternalMemoryNativeKV,
    Pi05ExternalMemoryPerLayer,
)
from lerobot.policies.pi05.modeling_pi05 import PaliGemmaWithExpertModel, PI05Policy, PI05Pytorch
from lerobot.policies.pi_gemma import PiGemmaForCausalLM, PiGemmaModel
from lerobot.policies.storage.configuration_storage import StorageMemoryConfig
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

MODES = ("last_hidden", "hidden_token", "native_kv")


def memory_config():
    return StorageMemoryConfig(
        num_layers=2,
        query_token_dim=10,
        kv_input_dim=16,
        input_mode="qkv_source",
        num_heads=2,
        head_k_dim=4,
        head_v_dim=3,
        output_mode="emit_slots",
        memory_slots=3,
        use_intra_frame_mixer=False,
    )


def tiny_model(mode, num_attention_heads=2, mixer=False):
    """Use production split-pass/denoise code with a tiny, frozen prefix model."""
    storage = memory_config()
    storage.use_intra_frame_mixer = mixer
    if mode == "native_kv":
        storage.kv_input_dim = 4
        storage.input_mode = "qkv_source"
    config = PI05Config(
        chunk_size=3,
        n_action_steps=3,
        max_action_dim=2,
        external_storage=storage,
        external_storage_mode=mode,
        train_expert_only=True,
        device="cpu",
    )
    config.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))}
    bridge = PaliGemmaWithExpertModel.__new__(PaliGemmaWithExpertModel)
    nn.Module.__init__(bridge)
    bridge.freeze_vision_encoder = False
    bridge.train_expert_only = True
    bridge.paligemma = nn.Module()
    bridge.paligemma.model = nn.Module()
    bridge.paligemma.model.vision_tower = nn.Linear(4, 4)
    vlm_cfg = GemmaConfig(
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=24,
    )
    vlm_cfg.use_adarms = False
    vlm_cfg.adarms_cond_dim = None
    bridge.paligemma.model.language_model = PiGemmaModel(vlm_cfg)
    expert_cfg = GemmaConfig(
        hidden_size=12,
        intermediate_size=20,
        num_hidden_layers=2,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=24,
    )
    expert_cfg.use_adarms = True
    expert_cfg.adarms_cond_dim = 12
    bridge.gemma_expert = PiGemmaForCausalLM(expert_cfg)
    bridge._set_requires_grad()
    model = PI05Pytorch.__new__(PI05Pytorch)
    nn.Module.__init__(model)
    model.config = config
    model.paligemma_with_expert = bridge
    model.gradient_checkpointing_enabled = False
    model.rtc_processor = None
    model.action_in_proj = nn.Linear(2, 12)
    model.action_out_proj = nn.Linear(12, 2)
    model.time_mlp_in = nn.Linear(12, 12)
    model.time_mlp_out = nn.Linear(12, 12)
    kwargs = {
        "config": storage,
        "vlm_width": 16,
        "expert_width": 12,
        "num_expert_layers": 2,
        "num_kv_heads": 1,
        "head_dim": 4,
    }
    if mode == "native_kv":
        model.external_memory = Pi05ExternalMemoryNativeKV(**kwargs, source_head_dim=4)
    elif mode == "hidden_token":
        model.external_memory = Pi05ExternalMemoryPerLayer(**kwargs)
    else:
        model.external_memory = Pi05ExternalMemory(**kwargs)

    # The image encoder is outside these integration tests. All subsequent VLM
    # and expert computations, including norm, RoPE, cache and attention, are real.
    def embed_prefix(self, images, img_masks, tokens, masks, states=None, state_masks=None):
        return images[0], masks, torch.zeros_like(masks)

    model.embed_prefix = types.MethodType(embed_prefix, model)
    return model


def randomize_readout(model):
    # Exercise the cross-layer history-dependent query path beyond its zero-init
    # fusion. Raw readouts themselves have no zero-initialized output projection.
    for name, param in model.external_memory.named_parameters():
        if name.endswith("out_proj.weight"):
            nn.init.normal_(param, std=0.15)


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(33)
    torch.set_num_threads(1)


def policy(mode):
    model = tiny_model(mode if mode != "none" else "last_hidden", mixer=True)
    randomize_readout(model)
    model.config.num_inference_steps = 2
    model.config.n_action_steps = 2
    if mode == "none":
        model.external_memory = None
        model.config.external_storage = None
    result = PI05Policy.__new__(PI05Policy)
    nn.Module.__init__(result)
    result.config, result.model, result.rtc_processor = model.config, model, None
    result._preprocess_images = lambda batch: ([batch["prefix"]], [])
    result.reset()
    return result.eval()


def observation():
    mask = torch.tensor([[True, True, False, True, False]])
    return {
        "prefix": torch.randn(1, 5, 16),
        OBS_LANGUAGE_TOKENS: mask.long(),
        OBS_LANGUAGE_ATTENTION_MASK: mask,
    }


@pytest.mark.parametrize("mode", ("none", *MODES))
def test_frame_updates_and_action_queue_have_independent_cadence(mode):
    instance = policy(mode)
    with patch.object(instance.model, "embed_prefix", wraps=instance.model.embed_prefix) as encode:
        for _ in range(4):
            assert instance.select_action(observation()).shape == (1, 2)
    assert encode.call_count == (2 if mode == "none" else 4)


@pytest.mark.parametrize("mode", MODES)
def test_split_context_matches_direct_inference_and_is_reusable(mode):
    direct = policy(mode)
    split = copy.deepcopy(direct)
    split.reset()
    for _ in range(3):
        batch, noise = observation(), torch.randn(1, 3, 2)
        expected = direct.predict_action_chunk(batch=batch, noise=noise)
        context = split.update_observation(batch)
        states = [state.clone() for state in split.model.external_memory.inference_states]
        actual = split.predict_action_chunk(context=context, noise=noise)
        repeated = split.predict_action_chunk(context=context, noise=noise)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
        assert context.prefix_past_key_values.get_seq_length() == 5
        for before, after in zip(states, split.model.external_memory.inference_states, strict=True):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
    split.update_observation(observation())
    older = split.predict_action_chunk(context=context, noise=noise)
    torch.testing.assert_close(older, actual, rtol=0, atol=0)


@pytest.mark.parametrize("mode", MODES)
def test_readout_precedes_write_and_reset_invalidates_context(mode):
    instance = policy(mode)
    context = instance.update_observation(observation())
    readouts = context.memory_readouts
    if isinstance(readouts, torch.Tensor):
        readouts = [readouts]
    assert all(torch.count_nonzero(value) == 0 for value in readouts)
    assert any(torch.count_nonzero(value) > 0 for value in instance.model.external_memory.inference_states)
    with pytest.raises(ValueError, match="exactly one"):
        instance.predict_action_chunk()
    instance.reset()
    assert instance.model.external_memory.inference_states is None
    assert not instance._action_queue
    with pytest.raises(ValueError, match="before reset"):
        instance.predict_action_chunk(context=context)


def test_config_defaults_registration_and_unsupported_memory_family():
    assert PI05Config(device="cpu").external_storage is None
    for config in ({"num_layers": 2}, {"type": "dram", "num_layers": 2}):
        assert draccus.decode(ExternalStorageConfig, config).type == "dram"
    with pytest.raises(DecodingError):
        draccus.decode(ExternalStorageConfig, {"type": "gru"})


def test_dram_rejects_loss_forward():
    with pytest.raises(NotImplementedError, match="inference only"):
        policy("native_kv").forward({})
