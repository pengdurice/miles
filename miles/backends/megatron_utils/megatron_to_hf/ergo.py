import torch

from miles.backends.megatron_utils.misc_utils import strip_param_name_prefix
from miles.utils.mxfp4 import MXFP4_GROUP_SIZE, dequantize_mxfp4_rows
from miles_plugins.models.ergo import weight_mapping


def convert_ergo_to_hf(args, name, param):
    name = strip_param_name_prefix(name)
    if param.dtype == torch.uint8:
        # a LoRA trainer's frozen MXFP4 experts; every target takes their exact BF16 values and packs them as it needs
        param = dequantize_mxfp4_rows(param, MXFP4_GROUP_SIZE)
    shapes = weight_mapping.ErgoShapes(
        num_attention_heads=args.backend.num_attention_heads,
        num_query_groups=args.backend.num_query_groups,
        head_dim=args.backend.kv_channels,
        hidden_size=args.backend.hidden_size,
    )
    return [(weight_mapping.hf_name(name), weight_mapping.to_hf(name, param, shapes))]
