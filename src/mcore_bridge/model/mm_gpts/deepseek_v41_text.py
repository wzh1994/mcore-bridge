# Copyright (c) ModelScope Contributors. All rights reserved.
"""Text policy support for Core releases that provide CSA2 in megatron.bridge."""
import torch
from dataclasses import fields
from megatron.core.process_groups_config import ProcessGroupCollection
from operator import attrgetter

from mcore_bridge.bridge import GPTBridge
from mcore_bridge.config import ModelConfig
from mcore_bridge.utils import SafetensorLazyLoader

from ..register import ModelLoader


def text_config_fields(hf_config):
    """Keep HF block IDs on the checkpoint, use physical attention/MoE pairs in Core."""
    from megatron.bridge.models.deepseek.deepseek_v41.modeling import released_config

    text = released_config.get_text_config(hf_config)
    values = released_config.transformer_fields(text)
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
    from megatron.bridge.models.deepseek.deepseek_v41.deepseek_v41_bridge import resolve_engram_token_map
    from megatron.bridge.models.deepseek.deepseek_v41.deepseek_v41_config import (DeepSeekV41ModelConfig,
                                                                                  DeepSeekV41TransformerConfig)
    from megatron.bridge.models.deepseek.deepseek_v41.modeling import released_config

    text = released_config.get_text_config(config.hf_config)
    options = released_config.transformer_fields(text)
    # Carry the caller's execution settings into the model-specific config.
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
    """A crop renumbers the layer owning a table, but the hash seed belongs to its original block."""
    from megatron.bridge.models.deepseek.deepseek_v41.modeling import engram_hash, released_config

    text = released_config.get_text_config(hf_config)
    original = released_config.get_field(text, 'original_layer_ids')
    sizes = released_config.get_field(text, 'engram_num_embeddings')
    for i, block in enumerate(released_config.get_field(text, 'engram_layer_ids', []) or []):
        engram = model.decoder.layers[2 * block].engram
        if sizes and int(engram.primes.sum()) != sizes[i]:
            raise ValueError(f'Engram table size mismatch at block {block}.')
        if original:
            factors = engram_hash.engram_hash_multipliers(original[block], model.config.engram_max_ngram_size,
                                                          model.config.engram_compressed_vocab_size)
            engram.multipliers.copy_(engram.multipliers.new_tensor(factors))


class DeepseekV41TextLoader(ModelLoader):

    def build_model(self, pre_process=True, post_process=True, vp_stage=None):
        from megatron.bridge.models.deepseek.deepseek_v41.modeling.model import DeepSeekV41HybridModel

        config = self.config
        if not config.language_model_only or config.mtp_num_layers:
            raise NotImplementedError('DeepSeek-V4.1 on this Core version requires language_model_only without MTP.')
        if not pre_process or not post_process or vp_stage is not None or torch.distributed.get_world_size() != 1:
            raise NotImplementedError('DeepSeek-V4.1 text checkpoint conversion requires a single rank.')
        if config.fp8_param or getattr(config, 'fp4_param', False):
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
        self._set_linear_is_expert(model)
        return model


def _expert_weights(mlp, count):
    experts = mlp.experts
    for index in range(count):
        if hasattr(experts, 'local_experts'):
            expert = experts.local_experts[index]
            pair, down = expert.linear_fc1.weight, expert.linear_fc2.weight
        else:
            pair = getattr(experts.linear_fc1, f'weight{index}')
            down = getattr(experts.linear_fc2, f'weight{index}')
        yield f'experts.{index}', pair, down
    yield 'shared_experts', mlp.shared_experts.linear_fc1.weight, mlp.shared_experts.linear_fc2.weight


def _text_weights(model):
    """Yield released names and writable views in HF row order, shared by import and export."""
    from megatron.bridge.models.deepseek.deepseek_v41.modeling import checkpoint_names as names

    for path, name in names.GLOBAL_NAMES.items():
        yield name, (attrgetter(path)(model), )
    layers = model.decoder.layers
    for block, (attn, moe) in enumerate(zip(layers[::2], layers[1::2])):
        prefix = f'layers.{block}.'
        role = attn.role
        mapping = names.attention_names(role.compress_ratio, role.is_kv_source, role.is_index_source)
        for layer, kind, table in [(attn, 'attn', mapping), (moe, 'ffn', names.MOE_NAMES)]:
            for path, key in table.items():
                yield prefix + key, (attrgetter(path)(layer.inner_layer), )
            hc = layer.hyper_connection
            yield prefix + f'hc_{kind}_fn', (hc.mapping_proj.weight, )
            yield prefix + f'hc_{kind}_base', (hc.bias, )
            yield prefix + f'hc_{kind}_scale', (hc.alpha_pre, hc.alpha_post, hc.alpha_res)
        for expert, pair, down in _expert_weights(moe.inner_layer.mlp, model.config.num_moe_experts):
            gate, up = pair.chunk(2)
            for projection, weight in [('w1', gate), ('w2', down), ('w3', up)]:
                yield prefix + f'ffn.{expert}.{projection}.weight', (weight, )
        if attn.engram is not None:
            engram = attn.engram
            yield prefix + names.ENGRAM_TABLE_NAME, tuple(table.weight for table in engram.embedding.tables)
            yield prefix + 'engram.wkv.weight', (engram.wkv.weight, )
            for key in ('q_weight', 'k_weight'):
                yield prefix + 'engram.' + key, (getattr(engram, key).view(model.config.mhc_num_residual_streams, -1), )


def _source_pair(source, name, device):
    """Validate the released block or row scale before any cast can erase its precision."""
    from megatron.bridge.models.deepseek.deepseek_v41.modeling import checkpoint_names as names

    weight = source[name].load().to(device)
    pair = {name: weight}
    scale_name = names.scale_name(name)
    if weight.dtype in (torch.float8_e4m3fn, torch.int8):
        if scale_name not in source:
            raise ValueError(f'Missing scale {scale_name} for {name}.')
        scale = source[scale_name].load().to(device)
        rows, cols = weight.shape
        if weight.dtype == torch.int8:
            expected = (rows, cols // 16)
        elif names.is_engram_table(name):
            expected = (rows, cols // 32)
        else:
            expected = ((rows + 31) // 32, (cols + 31) // 32)
        if scale.dtype != torch.float8_e8m0fnu or scale.shape != expected:
            raise ValueError(f'Expected UE8M0 {expected} for {scale_name}, got {scale.dtype} {tuple(scale.shape)}.')
        pair[scale_name] = scale
    elif scale_name in source:
        raise ValueError(f'Unexpected scale {scale_name} for {weight.dtype}.')
    return pair


class DeepseekV41TextBridge(GPTBridge):
    """Convert alternating attention and MoE layers, preserving the released mixed storage."""

    def __init__(self, config):
        super().__init__(config)
        # Restoring a training checkpoint can bypass the initial HF weight load.
        self._source_model_dir = config.hf_config.name_or_path

    def _convert(self, mg_models, hf_state_dict, hf_prefix, to_mcore, tqdm_desc='Converting: '):
        from megatron.bridge.models.deepseek.deepseek_v41.modeling import checkpoint_names as names

        if self._peft_format or len(mg_models) != 1 or hf_prefix:
            raise NotImplementedError('DeepSeek-V4.1 text conversion requires one full model.')
        model = mg_models[0]
        if to_mcore:
            # Float16Module casts buffers too. HF loading bypasses Core's state-dict hook,
            # so restore FP32 before copying the released routing offsets into the model.
            for layer in model.decoder.layers[1::2]:
                layer.inner_layer.mlp.router._maintain_float32_expert_bias()
            yield from self._transfer(model, hf_state_dict, True)
            return
        if not self._source_model_dir:
            raise ValueError('DeepSeek-V4.1 export needs the source checkpoint to resolve quantization scales.')
        with SafetensorLazyLoader(self._source_model_dir) as loader:
            source = loader.get_state_dict()
            yield from self._transfer(model, source, False)
            for key in sorted(source):
                if names.is_source_only(key):
                    yield key, source[key].load().to(self._target_device or model.output_layer.weight.device)

    def _transfer(self, model, source, load):
        from megatron.bridge.models.deepseek.deepseek_v41.modeling import checkpoint_io
        from megatron.bridge.models.deepseek.deepseek_v41.modeling import checkpoint_names as names

        seen = set()
        for name, views in _text_weights(model):
            if name in seen:
                raise ValueError(f'Duplicate DeepSeek-V4.1 mapping for {name}.')
            device = views[0].device
            pair = _source_pair(source, name, device)
            seen.update(pair)
            if load:
                tensor = checkpoint_io.dequantize_released_weight(name, pair)
                shape = (sum(v.size(0) for v in views), *views[0].shape[1:])
                if tensor.shape != shape:
                    raise ValueError(f'Expected {shape} for {name}, got {tuple(tensor.shape)}.')
                for view, rows in zip(views, tensor.split([v.size(0) for v in views])):
                    view.copy_(rows)
            else:
                tensor = views[0] if len(views) == 1 else torch.cat(views)
                for key, value in checkpoint_io.quantize_like_release(name, tensor, pair).items():
                    yield key, value.to(self._target_device or device)
        unexpected = sorted(k for k in source.keys() - seen if not names.is_source_only(k))
        if unexpected:
            raise ValueError(f'Unexpected DeepSeek-V4.1 weights: {unexpected}')
