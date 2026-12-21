import json

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("mbridge")
from mbridge.core import LLMBridge  # noqa: E402
from miles_plugins.mbridge.ergo import ErgoBridge, _ErgoSafeTensorIO  # noqa: E402

NUM_EXPERTS = 8
STACKS = ("layers.1.feed_forward.up_proj", "layers.1.feed_forward.down_proj")
DENSE = "layers.0.attention.wo"


@pytest.fixture
def tensors():
    torch.manual_seed(0)
    weights = {stack: torch.randn(NUM_EXPERTS, 4, 6, dtype=torch.bfloat16) for stack in STACKS}
    weights[DENSE] = torch.randn(6, 4, dtype=torch.bfloat16)
    return weights


def _write_release_layout(path, tensors):
    """model.safetensors.index.json, each expert stack whole in one shard."""
    shards = {"model-00001.safetensors": [STACKS[0], DENSE], "model-00002.safetensors": [STACKS[1]]}
    for shard, names in shards.items():
        save_file({name: tensors[name].contiguous() for name in names}, path / shard)
    weight_map = {name: shard for shard, names in shards.items() for name in names}
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def _write_export_layout(path, tensors):
    """ergo_export_manifest.json, each expert stack split into two slabs in different shards."""
    half = NUM_EXPERTS // 2
    shards = {"a.safetensors": {DENSE: tensors[DENSE]}, "b.safetensors": {}}
    for stack in STACKS:
        shards["a.safetensors"][f"{stack}[0:{half}]"] = tensors[stack][:half]
        shards["b.safetensors"][f"{stack}[{half}:{NUM_EXPERTS}]"] = tensors[stack][half:]
    manifest = []
    for shard, content in shards.items():
        save_file({name: t.contiguous() for name, t in content.items()}, path / shard)
        manifest += [{"tensor": name, "shard": shard} for name in content]
    (path / "ergo_export_manifest.json").write_text(json.dumps({"shards": manifest}))


@pytest.fixture
def both_layouts(tmp_path, tensors):
    release, export = tmp_path / "release", tmp_path / "export"
    release.mkdir()
    export.mkdir()
    _write_release_layout(release, tensors)
    _write_export_layout(export, tensors)
    return _ErgoSafeTensorIO(str(release)), _ErgoSafeTensorIO(str(export))


def test_release_and_export_layouts_read_the_same_expert_slabs(both_layouts, tensors):
    release, export = both_layouts
    names = [f"{stack}[{e}:{e + 1}]" for stack in STACKS for e in range(NUM_EXPERTS)] + [f"{STACKS[0]}[5:7]", DENSE]
    from_release, from_export = release.load_some_hf_weight(names), export.load_some_hf_weight(names)
    for name in names:
        assert torch.equal(from_release[name], from_export[name]), name
    for e in range(NUM_EXPERTS):
        expected = tensors[STACKS[0]][e : e + 1]
        assert torch.equal(from_release[f"{STACKS[0]}[{e}:{e + 1}]"], expected)
        # the comparison resolves a one-expert offset
        assert not torch.equal(
            from_release[f"{STACKS[0]}[{e}:{e + 1}]"], tensors[STACKS[0]][(e + 1) % NUM_EXPERTS :][:1]
        )


def test_release_layout_rejects_a_slab_past_the_stack(both_layouts):
    release, _ = both_layouts
    with pytest.raises(AssertionError, match="exceeds"):
        release.load_some_hf_weight([f"{STACKS[0]}[{NUM_EXPERTS}:{NUM_EXPERTS + 1}]"])


def test_mxfp4_expert_slab_dequantizes_and_transposes_to_bridge_layout(tmp_path):
    from miles.utils.mxfp4 import MXFP4_GROUP_SIZE, dequantize_mxfp4

    in_features, out_features = 64, 12
    torch.manual_seed(1)
    packed = torch.randint(0, 256, (NUM_EXPERTS, out_features, in_features // 2), dtype=torch.uint8)
    scales = torch.randint(120, 135, (NUM_EXPERTS, out_features, in_features // MXFP4_GROUP_SIZE), dtype=torch.uint8)
    shard = "model-00001.safetensors"
    save_file({STACKS[0]: packed, f"{STACKS[0]}_scale": scales}, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {STACKS[0]: shard, f"{STACKS[0]}_scale": shard}})
    )

    io = _ErgoSafeTensorIO(str(tmp_path))
    loaded = io.load_some_hf_weight([f"{STACKS[0]}[2:5]"])[f"{STACKS[0]}[2:5]"]

    expected = dequantize_mxfp4(packed[2:5], scales[2:5], MXFP4_GROUP_SIZE).transpose(1, 2)
    assert loaded.dtype == torch.bfloat16
    assert loaded.shape == (3, in_features, out_features)
    assert torch.equal(loaded, expected)


def _write_mxfp4_release(path):
    """A `quant_method: mxfp4` release of both stacks, every block scale and code drawn at random."""
    out_in = {STACKS[0]: (12, 64), STACKS[1]: (64, 96)}
    generator = torch.Generator().manual_seed(1)
    tensors = {}
    for stack, (out_features, in_features) in out_in.items():
        codes, scales = (NUM_EXPERTS, out_features, in_features // 2), (NUM_EXPERTS, out_features, in_features // 32)
        tensors[stack] = torch.randint(0, 256, codes, dtype=torch.uint8, generator=generator)
        tensors[f"{stack}_scale"] = torch.randint(120, 135, scales, dtype=torch.uint8, generator=generator)
    save_file(tensors, path / "model-00001.safetensors")
    weight_map = {name: "model-00001.safetensors" for name in tensors}
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def test_kept_mxfp4_slab_holds_the_values_of_the_bf16_load(tmp_path):
    """The packed rows a frozen expert keeps decode to exactly the weight a BF16 expert loads, in Megatron's layout."""
    from miles.utils.mxfp4 import MXFP4_GROUP_SIZE, dequantize_mxfp4_rows, mxfp4_row_width

    _write_mxfp4_release(tmp_path)
    bf16, kept = _ErgoSafeTensorIO(str(tmp_path)), _ErgoSafeTensorIO(str(tmp_path), keep_mxfp4=True)
    for stack in STACKS:
        for expert in range(NUM_EXPERTS):
            name = f"{stack}[{expert}:{expert + 1}]"
            ((expected,), rows) = bf16.load_one_hf_weight(name), kept.load_one_hf_weight(name)
            in_features, out_features = expected.shape
            assert rows.dtype == torch.uint8
            assert rows.shape == (out_features, mxfp4_row_width(in_features, MXFP4_GROUP_SIZE))
            assert torch.equal(dequantize_mxfp4_rows(rows, MXFP4_GROUP_SIZE), expected.t())


def test_keeping_mxfp4_rejects_a_bf16_checkpoint(tmp_path, tensors):
    _write_release_layout(tmp_path, tensors)
    with pytest.raises(AssertionError, match="keeps its experts as MXFP4"):
        _ErgoSafeTensorIO(str(tmp_path), keep_mxfp4=True).load_one_hf_weight(f"{STACKS[0]}[0:1]")


@pytest.mark.parametrize("expert_dtype", [torch.uint8, torch.bfloat16])
def test_bridge_keeps_mxfp4_only_for_models_that_hold_it(tmp_path, monkeypatch, expert_dtype):
    """The model's expert dtype decides, so full-parameter training still decodes the same release to BF16."""
    _write_mxfp4_release(tmp_path)
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.experts = torch.nn.Module()
    layer.mlp.experts.linear_fc1 = torch.nn.Module()
    layer.mlp.experts.linear_fc1.weight0 = torch.nn.Parameter(torch.empty(1, dtype=expert_dtype), requires_grad=False)
    layer.mlp.linear_fc1 = torch.nn.Linear(2, 2)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([layer])

    loaded = {}

    def _load(bridge, models, weights_path, memory_efficient):
        assert memory_efficient
        io = bridge._get_safetensor_io(weights_path)
        loaded["weight"] = io.load_one_hf_weight(f"{STACKS[0]}[0:1]")

    monkeypatch.setattr(LLMBridge, "load_weights", _load)
    bridge = ErgoBridge.__new__(ErgoBridge)
    monkeypatch.setattr(bridge, "_get_actual_hf_path", lambda path: path, raising=False)
    bridge.load_weights([model], str(tmp_path), memory_efficient=True)
    assert loaded["weight"].dtype == expert_dtype
