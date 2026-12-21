"""Ergo's packed wqkv adapter: TP-sharded B in MCore's per-group layout <-> the HF [q | k | v] packed lora_B; its
routed-expert adapters: EP-sharded per-expert A and B <-> the stacked tensors SGLang loads."""

from types import SimpleNamespace

import pytest
import torch

from miles.backends.megatron_utils.lora.native import registry
from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.modules import moe
from miles.backends.megatron_utils.lora.native.modules.moe import LoRAPerExpertLinear
from miles.backends.megatron_utils.lora.native.registry import MODEL_SPECS
from miles.backends.megatron_utils.lora.native.spec.attention import LoRAPackedQKV
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext, ProjectionSpec, ShardLayout
from miles_plugins.models.ergo import weight_mapping

NUM_HEADS, NUM_GROUPS, HEAD_DIM, HIDDEN, RANK = 8, 4, 16, 32, 4
PREFIX = "model.layers.0.attention."


class _Gather:
    """One rank's ParallelGather; `resolve_all` concatenates every rank's requests as the TP (or EP) all-gather does."""

    def __init__(self):
        self.requests, self.resolved = [], {}

    def request(self, local, cat_dim, group="tp"):
        index = len(self.requests)
        self.requests.append((local, cat_dim))
        return lambda: self.resolved[index]


def _resolve_all(gathers):
    for index, (_, cat_dim) in enumerate(gathers[0].requests):
        full = torch.cat([gather.requests[index][0] for gather in gathers], dim=cat_dim)
        for gather in gathers:
            gather.resolved[index] = full


def _adapter(tp_size: int, tp_rank: int) -> LoRAPackedQKV:
    config = SimpleNamespace(
        num_attention_heads=NUM_HEADS, num_query_groups=NUM_GROUPS, kv_channels=HEAD_DIM, sequence_parallel=False
    )
    context = AttachContext(
        lora=LoRAConfig(rank=RANK, alpha=8, dropout=0.0, target_modules=None),
        transformer_config=config,
        tp_size=tp_size,
        tp_rank=tp_rank,
        naming=None,
    )
    rows = (NUM_HEADS + 2 * NUM_GROUPS) * HEAD_DIM
    return LoRAPackedQKV(
        hf_prefix=PREFIX,
        projection=ProjectionSpec("wqkv", "qkv", ShardLayout.COLUMN),
        reference=torch.empty(rows // tp_size, HIDDEN),
        context=context,
        in_features=HIDDEN,
        out_features=rows // tp_size,
    )


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_packed_qkv_round_trips_and_matches_the_host_layout(tp_size):
    torch.manual_seed(0)
    full = {
        f"{PREFIX}wqkv.lora_A.weight": torch.randn(RANK, HIDDEN),
        f"{PREFIX}wqkv.lora_B.weight": torch.randn((NUM_HEADS + 2 * NUM_GROUPS) * HEAD_DIM, RANK),
    }
    adapters = [_adapter(tp_size, rank) for rank in range(tp_size)]
    # the host's rows are the checkpoint's wqkv regrouped per KV group, then TP-chunked
    host_layout = weight_mapping.ErgoShapes(NUM_HEADS, NUM_GROUPS, HEAD_DIM, RANK)
    host_b = weight_mapping.to_megatron(
        "decoder.layers.0.self_attention.linear_qkv.weight", full[f"{PREFIX}wqkv.lora_B.weight"], host_layout
    ).chunk(tp_size)
    for rank, adapter in enumerate(adapters):
        for parameter, tensor in adapter.load_plan(full.__getitem__):
            parameter.data.copy_(tensor)
        assert torch.equal(adapter.qkv_B.data, host_b[rank])

    gathers = [_Gather() for _ in adapters]
    plans = [adapter.export_plan(gather) for adapter, gather in zip(adapters, gathers, strict=True)]
    _resolve_all(gathers)
    for plan in plans:
        exported = {name: tensor() if callable(tensor) else tensor for name, tensor in plan}
        assert exported.keys() == full.keys()
        for name, tensor in exported.items():
            assert torch.equal(tensor, full[name]), name


def test_ergo_spec_adapts_attention_shared_and_routed_experts_not_the_dense_ffn():
    spec = MODEL_SPECS["ergo"]
    assert spec.attaches("model.layers.3.attention.wqkv") and spec.attaches("model.layers.3.attention.wo")
    assert spec.attaches("model.layers.1.feed_forward.shared_up_proj")
    assert spec.attaches("model.layers.1.feed_forward.shared_down_proj")
    assert spec.attaches("model.layers.*.feed_forward.experts.up_proj")
    assert spec.attaches("model.layers.*.feed_forward.experts.down_proj")
    assert not spec.attaches("model.layers.0.feed_forward.up")
    # the base expert stack, which the engine loads as base weights
    assert not spec.attaches("model.layers.1.feed_forward.up_proj")


def test_ergo_routed_experts_train_per_expert_factors():
    targets = ["model.layers.*.feed_forward.experts.up_proj", "model.layers.*.feed_forward.experts.down_proj"]
    common = dict(hf_modules=[], lora_type="canonical_lora")
    config = {"model_type": "ergo"}
    assert registry.resolve_adapter_targets(config, targets, experts_shared_outer_loras=False, **common) == targets
    with pytest.raises(AssertionError, match="per-expert"):
        registry.resolve_adapter_targets(config, targets, experts_shared_outer_loras=True, **common)
    # SGLang wraps the experts only with both projections targeted
    with pytest.raises(AssertionError, match="together"):
        registry.resolve_adapter_targets(config, targets[:1], experts_shared_outer_loras=False, **common)


NUM_EXPERTS, IN_FEATURES, OUT_FEATURES = 4, 6, 10
EXPERT_PREFIX = "model.layers.1.feed_forward.experts."


def _expert_adapter(ep_size: int) -> LoRAPerExpertLinear:
    context = AttachContext(
        lora=LoRAConfig(rank=RANK, alpha=8, dropout=0.0, target_modules=None),
        transformer_config=SimpleNamespace(),
        tp_size=1,
        tp_rank=0,
        naming=None,
    )
    return LoRAPerExpertLinear(
        hf_prefix=EXPERT_PREFIX,
        hf_leaf="up_proj",
        reference=torch.empty(OUT_FEATURES, IN_FEATURES),
        context=context,
        num_local_experts=NUM_EXPERTS // ep_size,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        is_ep=ep_size > 1,
    )


@pytest.mark.parametrize("ep_size", [1, 2])
def test_routed_expert_adapter_round_trips_and_applies_each_experts_factors(ep_size, monkeypatch):
    """Each EP rank holds its experts' slice of the stacked [experts, ...] factors, and the token buffer's
    segments (grouped by local expert) get their own expert's B @ A."""
    torch.manual_seed(0)
    full = {
        f"{EXPERT_PREFIX}up_proj.lora_A.weight": torch.randn(NUM_EXPERTS, RANK, IN_FEATURES),
        f"{EXPERT_PREFIX}up_proj.lora_B.weight": torch.randn(NUM_EXPERTS, OUT_FEATURES, RANK),
    }
    adapters = []
    for ep_rank in range(ep_size):
        monkeypatch.setattr(moe, "_ep_rank", lambda ep_rank=ep_rank: ep_rank)
        adapter = _expert_adapter(ep_size)
        for parameter, tensor in adapter.load_plan(full.__getitem__):
            parameter.data.copy_(tensor)
        adapters.append(adapter)

    gathers = [_Gather() for _ in adapters]
    plans = [adapter.export_plan(gather) for adapter, gather in zip(adapters, gathers, strict=True)]
    _resolve_all(gathers)
    for plan in plans:
        exported = {name: tensor() if callable(tensor) else tensor for name, tensor in plan}
        assert exported.keys() == full.keys()
        for name, tensor in exported.items():
            assert torch.equal(tensor, full[name]), name

    num_local = NUM_EXPERTS // ep_size
    tokens_per_expert = [3, 0, 2, 1][:num_local]
    for ep_rank, adapter in enumerate(adapters):
        x = torch.randn(sum(tokens_per_expert), IN_FEATURES)
        delta = adapter(x, torch.nn.Linear(1, 1).eval(), tokens_per_expert)
        expected = torch.cat(
            [
                segment
                @ (
                    full[f"{EXPERT_PREFIX}up_proj.lora_B.weight"][expert]
                    @ full[f"{EXPERT_PREFIX}up_proj.lora_A.weight"][expert]
                ).t()
                for expert, segment in zip(
                    range(ep_rank * num_local, (ep_rank + 1) * num_local),
                    x.split(tokens_per_expert),
                    strict=True,
                )
            ]
        )
        torch.testing.assert_close(delta, expected)


def test_mxfp4_expert_hosts_get_bf16_adapters_of_the_logical_width(monkeypatch):
    """Frozen MXFP4 hosts hold uint8 rows narrower than the expert's input; the adapters take the host's input width
    and compute dtype, and keep .allreduce=False for DDP and checkpointing."""
    from megatron.core import parallel_state

    monkeypatch.setattr(parallel_state, "get_expert_model_parallel_world_size", lambda: 1)
    mlp = torch.nn.Module()
    mlp.experts = torch.nn.Module()
    mlp.experts.num_local_experts = NUM_EXPERTS
    for attr, out_features, in_features in (("linear_fc1", 12, 64), ("linear_fc2", 64, 32)):
        host = torch.nn.Module()
        host.in_features, host.params_dtype = in_features, torch.bfloat16
        for index in range(NUM_EXPERTS):
            rows = torch.zeros(out_features, in_features // 2 + in_features // 32, dtype=torch.uint8)
            weight = torch.nn.Parameter(rows, requires_grad=False)
            weight.allreduce = False
            host.register_parameter(f"weight{index}", weight)
        setattr(mlp.experts, attr, host)
    context = AttachContext(
        lora=LoRAConfig(
            rank=RANK, alpha=8, dropout=0.0, target_modules=(f"{EXPERT_PREFIX}up_proj", f"{EXPERT_PREFIX}down_proj")
        ),
        transformer_config=SimpleNamespace(),
        tp_size=1,
        tp_rank=0,
        naming=SimpleNamespace(block_prefix=lambda layer, parameter, leaves: EXPERT_PREFIX),
    )

    assert MODEL_SPECS["ergo"].experts.attach(mlp, None, context) == 2

    fc1, fc2 = mlp.experts.lora_fc1_adapter, mlp.experts.lora_fc2_adapter
    assert fc1.lora_A.shape == (NUM_EXPERTS, RANK, 64) and fc1.lora_B.shape == (NUM_EXPERTS, 12, RANK)
    assert fc2.lora_A.shape == (NUM_EXPERTS, RANK, 32) and fc2.lora_B.shape == (NUM_EXPERTS, 64, RANK)
    parameters = [*fc1.parameters(), *fc2.parameters()]
    assert all(p.dtype == torch.bfloat16 and p.allreduce is False and p.requires_grad for p in parameters)
