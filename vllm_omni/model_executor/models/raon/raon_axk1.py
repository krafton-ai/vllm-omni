"""Raon integration helpers for vLLM's native AXK1 implementation."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.models.AXK1 import AXK1ForCausalLM
from vllm.model_executor.models.qwen3 import Qwen3Model

_POSITIVE_FIELDS = (
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "n_routed_experts",
    "n_shared_experts",
    "num_experts_per_tok",
    "moe_layer_freq",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
)


def get_raon_text_architecture(text_config: Any) -> str:
    model_type = getattr(text_config, "model_type", None)
    architectures = {
        "qwen3": "Qwen3ForCausalLM",
        "AXK1": "AXK1ForCausalLM",
    }
    if model_type not in architectures:
        raise ValueError(f"Unsupported Raon text_model_config.model_type={model_type!r}; expected 'qwen3' or 'AXK1'.")
    return architectures[model_type]


def validate_raon_axk1_interfaces(config: Any) -> None:
    text_config = config.text_model_config
    if getattr(text_config, "model_type", None) != "AXK1":
        return

    text_hidden_size = getattr(text_config, "hidden_size", None)
    for field in (
        "input_adaptor_config.output_size",
        "output_adaptor_config.output_size",
        "speaker_encoder_config.output_size",
    ):
        owner_name, attribute = field.split(".", 1)
        owner = getattr(config, owner_name, None)
        if owner is None and owner_name == "speaker_encoder_config":
            continue
        value = getattr(owner, attribute, None)
        if value != text_hidden_size:
            raise ValueError(
                f"Raon AXK1 interface mismatch: {field}={value!r} must match "
                f"text_model_config.hidden_size={text_hidden_size!r}."
            )

    projection_mode = getattr(config, "thinker_to_talker_projection_mode", None)
    if projection_mode != "mlp":
        raise ValueError(
            f"Raon AXK1 projection requires thinker_to_talker_projection_mode={projection_mode!r}; expected 'mlp'."
        )

    talker_hidden_size = getattr(config.talker_config, "hidden_size", None)
    if not isinstance(talker_hidden_size, int) or isinstance(talker_hidden_size, bool) or talker_hidden_size <= 0:
        raise ValueError(
            f"Raon AXK1 projection requires positive integer talker_config.hidden_size={talker_hidden_size!r}."
        )

    intermediate_size = getattr(config, "thinker_to_talker_intermediate_size", None)
    if intermediate_size is None:
        intermediate_size = getattr(config.talker_config, "intermediate_size", None)
    if not isinstance(intermediate_size, int) or isinstance(intermediate_size, bool) or intermediate_size <= 0:
        raise ValueError(
            f"Raon AXK1 projection requires positive integer thinker_to_talker_intermediate_size={intermediate_size!r}."
        )


def validate_raon_axk1_config(config: Any) -> None:
    model_type = getattr(config, "model_type", None)
    if model_type != "AXK1":
        raise ValueError(
            f"Raon AXK1 thinker requires text_model_config.model_type='AXK1'; got model_type={model_type!r}."
        )

    num_nextn_predict_layers = int(getattr(config, "num_nextn_predict_layers", 0) or 0)
    if num_nextn_predict_layers != 0:
        raise ValueError(
            "Raon AXK1 thinker does not support next-token prediction layers; "
            f"got num_nextn_predict_layers={num_nextn_predict_layers!r}."
        )

    for field, expected in (
        ("topk_method", "noaux_tc"),
        ("scoring_func", "sigmoid"),
    ):
        value = getattr(config, field, None)
        if value != expected:
            raise ValueError(f"Raon AXK1 thinker requires {field}={expected!r}; got {field}={value!r}.")

    for field in _POSITIVE_FIELDS:
        value = getattr(config, field, None)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"Raon AXK1 thinker requires positive integer {field}; got {field}={value!r}.")

    if config.num_experts_per_tok > config.n_routed_experts:
        raise ValueError(
            "Raon AXK1 num_experts_per_tok must not exceed n_routed_experts; "
            f"got num_experts_per_tok={config.num_experts_per_tok!r}, "
            f"n_routed_experts={config.n_routed_experts!r}."
        )

    first_k_dense_replace = getattr(config, "first_k_dense_replace", None)
    if (
        not isinstance(first_k_dense_replace, int)
        or isinstance(first_k_dense_replace, bool)
        or first_k_dense_replace < 0
        or first_k_dense_replace >= config.num_hidden_layers
    ):
        raise ValueError(
            "Raon AXK1 first_k_dense_replace must be a non-negative integer "
            "smaller than num_hidden_layers; "
            f"got first_k_dense_replace={first_k_dense_replace!r}, "
            f"num_hidden_layers={config.num_hidden_layers!r}."
        )

    ep_size = getattr(config, "ep_size", 1)
    if not isinstance(ep_size, int) or isinstance(ep_size, bool) or ep_size <= 0:
        raise ValueError(f"Raon AXK1 thinker requires positive integer ep_size; got ep_size={ep_size!r}.")
    if config.n_routed_experts % ep_size != 0:
        raise ValueError(
            "Raon AXK1 n_routed_experts must be divisible by ep_size; "
            f"got n_routed_experts={config.n_routed_experts!r}, "
            f"ep_size={ep_size!r}."
        )


def prefix_axk1_checkpoint_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    for name, weight in weights:
        native_name = name if name.startswith("model.") else f"model.{name}"
        yield native_name, weight


class RaonAXK1Model(nn.Module):
    """Expose native AXK1 as a Raon thinker without its language head."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        validate_raon_axk1_config(vllm_config.model_config.hf_config)

        native_prefix = f"{prefix}.native" if prefix else "native"
        self.native = AXK1ForCausalLM(
            vllm_config=vllm_config,
            prefix=native_prefix,
        )
        for layer in self.native.model.layers:
            if getattr(layer, "is_layer_sparse", None) is False and hasattr(layer, "post_mlp_layernorm"):
                del layer.post_mlp_layernorm
        del self.native.lm_head
        self.make_empty_intermediate_tensors = self.native.make_empty_intermediate_tensors

    @property
    def layers(self):
        return self.native.model.layers

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.native.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
    ):
        return self.native(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    @staticmethod
    def _restore_loaded_name(name: str) -> str:
        return name if name.startswith("native.") else f"native.{name}"

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        loaded = self.native.load_weights(prefix_axk1_checkpoint_weights(weights))
        return {self._restore_loaded_name(name) for name in loaded}


def build_raon_text_model(
    *,
    vllm_config: VllmConfig,
    prefix: str,
) -> nn.Module:
    model_type = getattr(vllm_config.model_config.hf_config, "model_type", None)
    if model_type == "qwen3":
        return Qwen3Model(vllm_config=vllm_config, prefix=prefix)
    if model_type == "AXK1":
        return RaonAXK1Model(vllm_config=vllm_config, prefix=prefix)
    raise ValueError(f"Unsupported Raon text backbone {model_type!r}; expected 'qwen3' or 'AXK1'.")
