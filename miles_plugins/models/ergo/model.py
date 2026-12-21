import copy
import logging
from functools import partial

import torch
from megatron.core.activations import squared_relu
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.utils import is_layer_window_attention
from megatron.training.arguments import core_transformer_config_from_args

from miles.backends.megatron_utils.fp32_param_utils import mark_param_dtype
from miles.backends.megatron_utils.megatron_config import has_hf_checkpoint
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.lora.utils import exports_hf_snapshots, is_lora_enabled
from miles_plugins.models.ergo.layers import ErgoMoELayer, ErgoTransformerLayer
from miles_plugins.models.ergo.ops import ErgoCastRMSNorm, ErgoRMSNorm
from miles_plugins.models.kimi_k3.mxfp4_experts import MXFP4ColumnParallelGroupedLinear, MXFP4RowParallelGroupedLinear

logger = logging.getLogger(__name__)


def check_ergo_config(config) -> None:
    """Ergo's semantics that come from Megatron flags (scripts/models/ergo.py) rather than from this plugin."""
    assert config.fp32_residual_connection
    assert config.activation_func is squared_relu and not config.gated_linear_unit
    assert config.rotary_interleaved and config.qk_layernorm
    assert config.window_size is not None and config.window_size[1] == 0
    # the global layers are exactly the full-attention, position-free ones
    for layer_number in range(1, config.num_layers + 1):
        is_global = not is_layer_window_attention(config.window_size, config.window_attn_skip_freq, layer_number)
        assert config.no_rope_freq[layer_number - 1] == is_global, f"layer {layer_number}: NoPE != full attention"
    assert config.moe_router_score_function == "sigmoid" and config.moe_router_enable_expert_bias
    assert config.moe_router_dtype == "fp32"


def frozen_experts_are_mxfp4(args) -> bool:
    """Whether the trainer keeps the routed experts as the MXFP4 release's bytes, a quarter of BF16.

    Only a LoRA actor can, because its routed experts never train. Any other run decodes the release to BF16, and so
    does a LoRA run that writes HF snapshots, which merge the adapters into BF16 experts.
    """
    load_path = getattr(args.backend, "load", None)  # config-access-exempt: conversion configs omit runtime load
    if not has_hf_checkpoint(load_path):
        return False
    quantization = getattr(
        load_hf_config(load_path), "quantization_config", None
    )  # config-access-exempt: the BF16 release has no quantization_config
    if not quantization or quantization["quant_method"] != "mxfp4":
        return False
    if not hasattr(args, "lora_rank"):  # config-access-exempt: conversion configs omit LoRA fields
        return False
    return is_lora_enabled(args) and args.trainer_role == "actor" and not exports_hf_snapshots(args)


def build_ergo_spec(config, vp_stage=None, *, mxfp4_experts: bool = False):
    block_spec = get_gpt_decoder_block_spec(config, use_transformer_engine=True, vp_stage=vp_stage)
    layer_specs = []
    for layer_spec in block_spec.layer_specs:
        layer_spec = copy.deepcopy(layer_spec)
        layer_spec.module = ErgoTransformerLayer
        submodules = layer_spec.submodules
        # the fp32 pre-norms run unfused, so the projections after them are plain linears
        submodules.input_layernorm = ErgoCastRMSNorm
        attention = submodules.self_attention.submodules
        attention.linear_qkv = TEColumnParallelLinear
        attention.q_layernorm = ErgoCastRMSNorm
        attention.k_layernorm = ErgoCastRMSNorm
        submodules.post_self_attn_layernorm = ErgoRMSNorm
        submodules.pre_mlp_layernorm = ErgoCastRMSNorm
        submodules.post_mlp_layernorm = ErgoRMSNorm
        mlp_submodules = submodules.mlp.keywords["submodules"]
        if submodules.mlp.func is MoELayer:
            submodules.mlp = partial(ErgoMoELayer, submodules=mlp_submodules)
            if mxfp4_experts:
                # partial(TEGroupedMLP, submodules=...)
                experts = mlp_submodules.experts.keywords["submodules"]
                experts.linear_fc1 = MXFP4ColumnParallelGroupedLinear
                experts.linear_fc2 = MXFP4RowParallelGroupedLinear
        else:
            mlp_submodules.linear_fc1 = TEColumnParallelLinear
        layer_specs.append(layer_spec)
    block_spec.layer_specs = layer_specs
    block_spec.layer_norm = ErgoCastRMSNorm
    return block_spec


def build_ergo_model(
    config,
    *,
    vocab_size: int,
    max_sequence_length: int,
    rotary_base: float,
    mxfp4_experts: bool = False,
    **kwargs,
) -> GPTModel:
    check_ergo_config(config)
    model = GPTModel(
        config=config,
        transformer_layer_spec=build_ergo_spec(config, vp_stage=kwargs.get("vp_stage"), mxfp4_experts=mxfp4_experts),
        vocab_size=vocab_size,
        max_sequence_length=max_sequence_length,
        position_embedding_type="rope",
        rotary_base=rotary_base,
        share_embeddings_and_output_weights=False,
        **kwargs,
    )
    if model.pre_process:
        # the checkpoint's embedding is fp32 and feeds the fp32 residual stream unrounded
        mark_param_dtype(model.embedding.word_embeddings.weight, torch.float32)
    return model


def ergo_model_provider(pre_process=True, post_process=True, vp_stage=None, *, args) -> GPTModel:
    mxfp4_experts = frozen_experts_are_mxfp4(args)
    logger.info(f"Ergo routed experts are held as {'frozen MXFP4 bytes' if mxfp4_experts else 'BF16'}")
    return build_ergo_model(
        core_transformer_config_from_args(args.backend),
        vocab_size=args.backend.padded_vocab_size,
        max_sequence_length=args.backend.max_position_embeddings,
        rotary_base=args.backend.rotary_base,
        mxfp4_experts=mxfp4_experts,
        pre_process=pre_process,
        post_process=post_process,
        vp_stage=vp_stage,
    )
