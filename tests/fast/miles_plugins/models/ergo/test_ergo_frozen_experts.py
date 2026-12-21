"""Which runs keep Ergo's routed experts as the MXFP4 release's bytes: LoRA actors that write no HF snapshot."""

import json
from types import SimpleNamespace

import pytest

ergo_model = pytest.importorskip("miles_plugins.models.ergo.model")


@pytest.fixture
def checkpoints(tmp_path):
    """load path per release: only the `quantization_config` of their config.json differs."""
    paths = {}
    for release, quantization in (("mxfp4", {"quant_method": "mxfp4"}), ("bf16", None)):
        path = tmp_path / release
        path.mkdir()
        config = {"model_type": "ergo", "vocab_size": 128}
        if quantization is not None:
            config["quantization_config"] = quantization
        (path / "config.json").write_text(json.dumps(config))
        paths[release] = str(path)
    return paths


def _args(load, **overrides):
    run = dict(
        backend=SimpleNamespace(load=load),
        lora_rank=16,
        lora_adapter_path=None,
        trainer_role="actor",
        save_hf=None,
        eval_uses_snapshots=False,
        eval_hf_dir=None,
        check_weight_update_replay_dir=None,
    )
    return SimpleNamespace(**(run | overrides))


def test_lora_actor_keeps_the_mxfp4_release_packed(checkpoints):
    assert ergo_model.frozen_experts_are_mxfp4(_args(checkpoints["mxfp4"])) is True
    assert ergo_model.frozen_experts_are_mxfp4(_args(checkpoints["bf16"])) is False


@pytest.mark.parametrize("overrides", [{"lora_rank": 0}, {"trainer_role": "critic"}, {"save_hf": "/tmp/hf"}])
def test_other_runs_decode_the_mxfp4_release_to_bf16(checkpoints, overrides):
    assert ergo_model.frozen_experts_are_mxfp4(_args(checkpoints["mxfp4"], **overrides)) is False


def test_conversion_configs_decode_to_bf16(checkpoints):
    assert ergo_model.frozen_experts_are_mxfp4(SimpleNamespace(backend=SimpleNamespace())) is False
    conversion = SimpleNamespace(backend=SimpleNamespace(load=checkpoints["mxfp4"]))
    assert ergo_model.frozen_experts_are_mxfp4(conversion) is False
