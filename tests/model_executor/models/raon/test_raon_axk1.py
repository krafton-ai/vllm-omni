"""Unit tests for the Raon wrapper around vLLM's native AXK1 model."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.models.utils import AutoWeightsLoader

from vllm_omni.model_executor.models.raon import raon_axk1
from vllm_omni.model_executor.models.raon.raon_axk1 import (
    RaonAXK1Model,
    build_raon_text_model,
    prefix_axk1_checkpoint_weights,
    validate_raon_axk1_config,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def make_axk1_config(**overrides):
    values = {
        "model_type": "AXK1",
        "hidden_size": 2048,
        "num_hidden_layers": 48,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "n_routed_experts": 128,
        "ep_size": 1,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        "q_lora_rank": 384,
        "kv_lora_rank": 128,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "topk_method": "noaux_tc",
        "scoring_func": "sigmoid",
        "num_nextn_predict_layers": 0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_accepts_local_axk1_contract():
    validate_raon_axk1_config(make_axk1_config())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_type", "qwen3"),
        ("num_nextn_predict_layers", 1),
        ("topk_method", "greedy"),
        ("scoring_func", "softmax"),
        ("n_routed_experts", 0),
        ("n_shared_experts", 0),
        ("num_experts_per_tok", 0),
        ("num_key_value_heads", 0),
        ("moe_layer_freq", 0),
        ("q_lora_rank", 0),
        ("kv_lora_rank", 0),
        ("qk_nope_head_dim", 0),
        ("qk_rope_head_dim", 0),
        ("v_head_dim", 0),
    ],
)
def test_rejects_unsupported_axk1_variants(field, value):
    with pytest.raises(ValueError, match=rf"{field}.*{value!r}"):
        validate_raon_axk1_config(make_axk1_config(**{field: value}))


def test_rejects_expert_count_not_divisible_by_ep_size():
    with pytest.raises(ValueError, match=r"n_routed_experts.*127.*ep_size.*8"):
        validate_raon_axk1_config(make_axk1_config(n_routed_experts=127, ep_size=8))


def test_rejects_more_selected_experts_than_routed_experts():
    with pytest.raises(
        ValueError,
        match=r"num_experts_per_tok.*129.*n_routed_experts.*128",
    ):
        validate_raon_axk1_config(make_axk1_config(num_experts_per_tok=129))


@pytest.mark.parametrize("first_k_dense_replace", [-1, 49])
def test_rejects_invalid_dense_layer_prefix(first_k_dense_replace):
    with pytest.raises(
        ValueError,
        match=rf"first_k_dense_replace.*{first_k_dense_replace!r}.*num_hidden_layers",
    ):
        validate_raon_axk1_config(make_axk1_config(first_k_dense_replace=first_k_dense_replace))


def test_prefixes_bare_raon_thinker_weights_exactly_once():
    weights = [
        ("embed_tokens.weight", torch.empty(0)),
        ("layers.1.self_attn.q_a_proj.weight", torch.empty(0)),
        ("layers.1.mlp.experts.7.gate_proj.weight", torch.empty(0)),
        ("layers.1.mlp.gate.e_score_correction_bias", torch.empty(0)),
        ("norm.weight", torch.empty(0)),
        ("model.layers.2.post_mlp_layernorm.weight", torch.empty(0)),
    ]

    assert [name for name, _ in prefix_axk1_checkpoint_weights(weights)] == [
        "model.embed_tokens.weight",
        "model.layers.1.self_attn.q_a_proj.weight",
        "model.layers.1.mlp.experts.7.gate_proj.weight",
        "model.layers.1.mlp.gate.e_score_correction_bias",
        "model.norm.weight",
        "model.layers.2.post_mlp_layernorm.weight",
    ]


def test_native_loaded_names_are_restored_to_wrapper_namespace():
    assert (
        RaonAXK1Model._restore_loaded_name("model.layers.1.mlp.experts.w13_weight")
        == "native.model.layers.1.mlp.experts.w13_weight"
    )


class FakeNativeAXK1ForCausalLM(nn.Module):
    def __init__(self, *, vllm_config, prefix):
        super().__init__()
        self.vllm_config = vllm_config
        self.prefix = prefix
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [
                FakeAXK1DecoderLayer(is_layer_sparse=False),
                FakeAXK1DecoderLayer(is_layer_sparse=True),
                FakeAXK1DecoderLayer(is_layer_sparse=None),
            ]
        )
        self.lm_head = nn.Linear(1, 1, bias=False)
        self.loaded_names = []
        self.forward_call = None

    def make_empty_intermediate_tensors(self, *args, **kwargs):
        return ("empty", args, kwargs)

    def embed_input_ids(self, input_ids):
        return input_ids + 1

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
    ):
        self.forward_call = {
            "input_ids": input_ids,
            "positions": positions,
            "intermediate_tensors": intermediate_tensors,
            "inputs_embeds": inputs_embeds,
        }
        return inputs_embeds

    def load_weights(self, weights):
        self.loaded_names.extend(name for name, _ in weights)
        return set(self.loaded_names)


class FakeAXK1DecoderLayer(nn.Module):
    def __init__(self, *, is_layer_sparse):
        super().__init__()
        self.is_layer_sparse = is_layer_sparse
        self.post_mlp_layernorm = nn.Linear(1, 1, bias=False)


@pytest.fixture
def fake_native_wrapper(monkeypatch):
    monkeypatch.setattr(
        raon_axk1,
        "AXK1ForCausalLM",
        FakeNativeAXK1ForCausalLM,
    )
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=make_axk1_config()))
    return RaonAXK1Model(
        vllm_config=vllm_config,
        prefix="outer.text_model",
    )


def test_wrapper_exposes_raon_thinker_surface(fake_native_wrapper):
    wrapper = fake_native_wrapper
    input_ids = torch.tensor([1, 2])
    positions = torch.tensor([0, 1])
    inputs_embeds = torch.ones(2, 3)
    intermediate_tensors = object()

    assert wrapper.native.prefix == "outer.text_model.native"
    assert wrapper.layers is wrapper.native.model.layers
    assert torch.equal(wrapper.embed_input_ids(input_ids), input_ids + 1)
    assert wrapper.make_empty_intermediate_tensors(2, dtype=torch.float32) == (
        "empty",
        (2,),
        {"dtype": torch.float32},
    )
    assert (
        wrapper(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )
        is inputs_embeds
    )
    assert wrapper.native.forward_call == {
        "input_ids": input_ids,
        "positions": positions,
        "intermediate_tensors": intermediate_tensors,
        "inputs_embeds": inputs_embeds,
    }


def test_load_weights_delegates_native_fused_loader_and_remaps_names(
    fake_native_wrapper,
):
    loaded = fake_native_wrapper.load_weights(
        [
            ("embed_tokens.weight", torch.empty(0)),
            ("norm.weight", torch.empty(0)),
        ]
    )

    assert fake_native_wrapper.native.loaded_names == [
        "model.embed_tokens.weight",
        "model.norm.weight",
    ]
    assert loaded == {
        "native.model.embed_tokens.weight",
        "native.model.norm.weight",
    }


def test_outer_auto_loader_preserves_wrapper_visible_loaded_names(
    fake_native_wrapper,
):
    parent = nn.Module()
    parent.text_model = fake_native_wrapper

    loaded = AutoWeightsLoader(parent).load_weights(
        [
            ("text_model.embed_tokens.weight", torch.empty(0)),
            ("text_model.norm.weight", torch.empty(0)),
        ]
    )

    assert fake_native_wrapper.native.loaded_names == [
        "model.embed_tokens.weight",
        "model.norm.weight",
    ]
    assert loaded == {
        "text_model.native.model.embed_tokens.weight",
        "text_model.native.model.norm.weight",
    }


def test_wrapper_discards_native_lm_head(fake_native_wrapper):
    assert not hasattr(fake_native_wrapper, "lm_head")
    assert not hasattr(fake_native_wrapper.native, "lm_head")
    assert all(not name.startswith("native.lm_head.") for name, _ in fake_native_wrapper.named_parameters())


def test_wrapper_discards_post_mlp_norm_only_from_explicitly_dense_layers(
    fake_native_wrapper,
):
    layers = fake_native_wrapper.native.model.layers

    assert not hasattr(layers[0], "post_mlp_layernorm")
    assert hasattr(layers[1], "post_mlp_layernorm")
    assert hasattr(layers[2], "post_mlp_layernorm")
    assert {
        name for name, _ in fake_native_wrapper.named_parameters() if name.endswith("post_mlp_layernorm.weight")
    } == {
        "native.model.layers.1.post_mlp_layernorm.weight",
        "native.model.layers.2.post_mlp_layernorm.weight",
    }

    loaded = fake_native_wrapper.load_weights(
        [
            (
                "layers.1.post_mlp_layernorm.weight",
                torch.empty(0),
            )
        ]
    )
    assert "native.model.layers.1.post_mlp_layernorm.weight" in loaded


def test_factory_keeps_qwen3_construction_unchanged(monkeypatch):
    sentinel = object()
    calls = []

    def fake_qwen3_model(**kwargs):
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(raon_axk1, "Qwen3Model", fake_qwen3_model)
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3")))

    assert (
        build_raon_text_model(
            vllm_config=vllm_config,
            prefix="text_model",
        )
        is sentinel
    )
    assert calls == [
        {
            "vllm_config": vllm_config,
            "prefix": "text_model",
        }
    ]


def test_factory_selects_axk1_wrapper(monkeypatch):
    sentinel = object()
    calls = []

    def fake_axk1_wrapper(**kwargs):
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(raon_axk1, "RaonAXK1Model", fake_axk1_wrapper)
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=make_axk1_config()))

    assert (
        build_raon_text_model(
            vllm_config=vllm_config,
            prefix="text_model",
        )
        is sentinel
    )
    assert calls == [
        {
            "vllm_config": vllm_config,
            "prefix": "text_model",
        }
    ]


def test_factory_rejects_unknown_backbone():
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="unknown")))

    with pytest.raises(
        ValueError,
        match=r"Unsupported Raon text backbone.*unknown.*qwen3.*AXK1",
    ):
        build_raon_text_model(
            vllm_config=vllm_config,
            prefix="text_model",
        )
