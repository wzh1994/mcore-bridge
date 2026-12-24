# Copyright (c) ModelScope Contributors. All rights reserved.
"""ModelScope adapter for the DeepSeek V4.1 text backbone bundled with Core 0.22."""
import torch
from dataclasses import fields
from megatron.bridge.hf_pretrained.state import StateDict, StateSource
from megatron.bridge.models.deepseek.deepseek_v41.deepseek_v41_bridge import DeepSeekV41Bridge, resolve_engram_token_map
from megatron.bridge.models.deepseek.deepseek_v41.deepseek_v41_config import (DeepSeekV41ModelConfig,
                                                                              DeepSeekV41TransformerConfig)
from megatron.bridge.models.deepseek.deepseek_v41.modeling import checkpoint_names, engram_hash, released_config
from megatron.bridge.models.deepseek.deepseek_v41.modeling.model import DeepSeekV41HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import mark_keep_in_fp32
from types import SimpleNamespace

from mcore_bridge.bridge import GPTBridge
from mcore_bridge.config import ModelConfig
from mcore_bridge.utils import SafetensorLazyLoader

from ..register import ModelLoader
from ..v41_fake_quant import v41_fake_qat_enabled
from .deepseek_v41_config import register_text_config

register_text_config(released_config.DeepseekV41Config)


def _transformer_fields(text):
    rope = released_config.get_field(text, 'rope_scaling') or {}
    if isinstance(rope.get('compress'), dict):
        # Bridge reads flat YaRN settings. Preserve the source config for round-trip export.
        text = dict(text if isinstance(text, dict) else vars(text), rope_scaling={**rope, **rope['compress']})
    return released_config.transformer_fields(text)


def text_config_fields(hf_config):
    text = released_config.get_text_config(hf_config)
    values = _transformer_fields(text)
    result = {k: v for k, v in values.items() if k in ModelConfig.__dataclass_fields__}
    result.update(
        hf_model_type=hf_config.model_type,
        llm_model_type='deepseek_v41_text',
        hf_config=hf_config,
        padded_vocab_size=released_config.get_field(text, 'vocab_size'),
        max_position_embeddings=released_config.get_field(text, 'max_position_embeddings'),
        position_embedding_type='none',
        engram_layer_ids=released_config.get_field(text, 'engram_layer_ids'),
        engram_enabled=bool(values['engram_layers']),
    )
    return result


def _stack_config(config):
    options = _transformer_fields(released_config.get_text_config(config.hf_config))
    # Propagate caller overrides and ModelConfig's V4.1 fusion constraints.
    for field in fields(DeepSeekV41TransformerConfig):
        if field.init and hasattr(config, field.name):
            options[field.name] = getattr(config, field.name)
    if options['engram_layers']:
        options['engram_token_map_path'] = config.engram_tokenizer_map or resolve_engram_token_map(
            config.hf_config.name_or_path, compressed_vocab_size=options['engram_compressed_vocab_size'])
        options['engram_freeze_tables'] = True
    stack = DeepSeekV41ModelConfig(
        transformer=DeepSeekV41TransformerConfig(**options),
        vocab_size=config.padded_vocab_size,
        seq_length=config.max_position_embeddings,
        position_embedding_type='none',
        share_embeddings_and_output_weights=False,
        should_pad_vocab=False,
    )
    stack.finalize()
    return stack.transformer


def _restore_engram_ids(model, hf_config):
    """A crop renumbers its layers, but hash seeds refer to the released blocks."""
    text = released_config.get_text_config(hf_config)
    original = released_config.get_field(text, 'original_layer_ids')
    sizes = released_config.get_field(text, 'engram_num_embeddings')
    blocks = released_config.get_field(text, 'engram_layer_ids', []) or []
    if sizes is not None and len(sizes) != len(blocks):
        raise ValueError('Expected one Engram table size per Engram layer.')
    for i, block in enumerate(blocks):
        engram = model.decoder.layers[2 * block].engram
        if sizes and int(engram.primes.sum()) != sizes[i]:
            raise ValueError(f'Engram table size mismatch at block {block}.')
        if original:
            factors = engram_hash.engram_hash_multipliers(original[block], model.config.engram_max_ngram_size,
                                                          model.config.engram_compressed_vocab_size)
            engram.multipliers.copy_(engram.multipliers.new_tensor(factors))


class DeepseekV41TextLoader(ModelLoader):

    def build_model(self, pre_process=True, post_process=True, vp_stage=None):
        config = self.config
        if not config.language_model_only or config.mtp_num_layers:
            raise NotImplementedError('DeepSeek-V4.1 on this Core version requires language_model_only without MTP.')
        if not pre_process or not post_process or vp_stage is not None or torch.distributed.get_world_size() != 1:
            raise NotImplementedError('DeepSeek-V4.1 text checkpoint conversion requires a single rank.')
        if config.fp8_param or getattr(config, 'fp4_param', False) or v41_fake_qat_enabled(config):
            raise NotImplementedError('DeepSeek-V4.1 text conversion uses dequantized training parameters.')
        model = DeepSeekV41HybridModel(
            config=_stack_config(config),
            vocab_size=config.padded_vocab_size,
            max_sequence_length=config.max_position_embeddings,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            share_embeddings_and_output_weights=False,
            pre_process=pre_process,
            post_process=post_process,
        )
        _restore_engram_ids(model, config.hf_config)
        for layer in model.decoder.layers[1::2]:
            # HF conversion copies directly into the buffers, bypassing Core's state-dict hooks.
            mark_keep_in_fp32(layer.inner_layer.mlp.router.expert_bias)
        self._set_linear_is_expert(model)
        return model


class _Checkpoint(StateSource):
    """Expose the existing lazy HF tensors, including caller-supplied key conversions."""

    def __init__(self, tensors):
        self.tensors = tensors
        self.keys_in_order = list(tensors)

    def get_all_keys(self):
        return self.keys_in_order

    def load_tensors(self, keys):
        return {key: self.tensors[key].load() for key in keys}


def _validate_checkpoint(source, text):
    """Check the complete key set and scale metadata before the first parameter copy."""
    expected = checkpoint_names.released_text_weight_names(text)
    missing = expected - source.keys()
    if missing:
        raise ValueError(f'Missing DeepSeek-V4.1 weights: {sorted(missing)}')
    scales = set()
    for name in expected:
        scale_name = checkpoint_names.scale_name(name)
        if scale_name is None:
            continue
        weight = source[name].load()
        if weight.dtype not in (torch.int8, torch.float8_e4m3fn):
            continue
        if scale_name not in source:
            raise ValueError(f'Missing scale {scale_name} for {name}.')
        scales.add(scale_name)
        scale = source[scale_name].load()
        rows, cols = weight.shape
        if weight.dtype == torch.int8:
            shape = (rows, cols // 16)
        elif checkpoint_names.is_engram_table(name):
            shape = (rows, cols // 32)
        else:
            shape = ((rows + 31) // 32, (cols + 31) // 32)
        if scale.dtype != torch.float8_e8m0fnu or scale.shape != shape:
            raise ValueError(f'Expected UE8M0 {shape} for {scale_name}, got {scale.dtype} {tuple(scale.shape)}.')
    unexpected = sorted(k for k in source.keys() - expected - scales if not checkpoint_names.is_source_only(k))
    if unexpected:
        raise ValueError(f'Unexpected DeepSeek-V4.1 weights: {unexpected}')


class DeepseekV41TextBridge(GPTBridge):

    def __init__(self, config):
        super().__init__(config)
        # A DCP resume can skip the initial HF load. Export still needs the original scales.
        self.hf_config = config.hf_config
        self._source_model_dir = config.hf_config.name_or_path

    def _checkpoint(self, tensors):
        _validate_checkpoint(tensors, released_config.get_text_config(self.hf_config))
        return SimpleNamespace(
            config=self.hf_config, state=StateDict(_Checkpoint(tensors)), model_name_or_path=self._source_model_dir)

    def _convert(self, mg_models, hf_state_dict, hf_prefix, to_mcore, tqdm_desc='Converting: '):
        if self._peft_format or len(mg_models) != 1 or hf_prefix:
            raise NotImplementedError('DeepSeek-V4.1 text conversion requires one full model.')
        bridge = DeepSeekV41Bridge()
        if to_mcore:
            bridge.load_weights_hf_to_megatron(self._checkpoint(hf_state_dict), mg_models)
            return
        if not self._source_model_dir:
            raise ValueError('DeepSeek-V4.1 export needs the source checkpoint to resolve quantization scales.')
        with SafetensorLazyLoader(self._source_model_dir) as loader:
            source = self._checkpoint(loader.get_state_dict())
            tasks = None
            if self._include_module_names is not None:
                tasks = [
                    task for task in bridge.build_conversion_tasks(source, mg_models)
                    if self._export_module_selected(task.param_name.rpartition('.')[0])
                ]
            device = self._target_device or mg_models[0].output_layer.weight.device
            for name, tensor in bridge.stream_weights_megatron_to_hf(
                    mg_models,
                    source,
                    cpu=torch.device(device).type == 'cpu',
                    show_progress=not self._disable_tqdm,
                    conversion_tasks=tasks):
                if tasks is not None and checkpoint_names.is_source_only(name):
                    continue
                yield name, tensor.to(device)
