# Copyright (c) ModelScope Contributors. All rights reserved.
"""Explicit Transformers registration for DeepSeek-V4.1 text policy entry points."""
from transformers import AutoConfig, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING


class DeepseekV41TextConfig(PretrainedConfig):
    model_type = 'deepseek_v41_text'
    # The release has separate main and compressed RoPE settings in addition to YaRN scaling.
    rope_scaling = None

    def __init__(self, rope_scaling=None, layer_types=None, **kwargs):
        super().__init__(**kwargs)
        self.rope_scaling = rope_scaling
        if layer_types:
            if len(layer_types) != self.num_hidden_layers or set(layer_types) - {
                    'sliding_attention', 'shared_compressed_attention'
            }:
                raise ValueError(f'Invalid DeepSeek-V4.1 attention layout: {layer_types}')
            self.layer_types = layer_types


class DeepseekV41Config(PretrainedConfig):
    model_type = 'deepseek_v41'
    sub_configs = {'text_config': DeepseekV41TextConfig}

    def __init__(self, text_config=None, **kwargs):
        super().__init__(**kwargs)
        if isinstance(text_config, dict):
            text_config = DeepseekV41TextConfig(**text_config)
        self.text_config = text_config


# Bridge's generic fallback holds a dict, whereas policy callers read text_config attributes.
_existing = CONFIG_MAPPING['deepseek_v41'] if 'deepseek_v41' in CONFIG_MAPPING else None
if _existing is None or _existing.__module__.endswith('deepseek_v41.modeling.released_config'):
    AutoConfig.register(DeepseekV41Config.model_type, DeepseekV41Config, exist_ok=True)
