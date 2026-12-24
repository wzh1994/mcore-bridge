# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from types import SimpleNamespace

from mcore_bridge.model.mm_gpts.deepseek_v41 import text_backend
from mcore_bridge.utils.safetensors import LazyTensor


def test_released_rope_and_attention_schedule():
    from mcore_bridge.model.mm_gpts.deepseek_v41_config import DeepseekV41Config
    text = {
        'num_hidden_layers': 2,
        'layer_types': ['sliding_attention', 'shared_compressed_attention'],
        'rope_scaling': {
            'factor': 16,
            'rope_type': 'yarn'
        },
        'rope_theta': 10000,
        'compress_rope_theta': 160000,
    }
    config = DeepseekV41Config(text_config=text)
    restored = DeepseekV41Config(**config.to_dict()).text_config
    for key, value in text.items():
        assert getattr(restored, key) == value


@pytest.fixture
def backend():
    if text_backend is None:
        pytest.skip('requires Core with bundled DeepSeek V4.1 Bridge')
    return text_backend


def test_text_backend_does_not_override_a_native_stack(monkeypatch):
    from mcore_bridge.model.mm_gpts import deepseek_v41
    monkeypatch.setattr(deepseek_v41, 'core_version', '0.22.0')
    monkeypatch.setattr(deepseek_v41, '_HYBRID_MODEL_AVAILABLE', True)
    assert deepseek_v41._get_text_backend() is None
    monkeypatch.setattr(deepseek_v41, '_HYBRID_MODEL_AVAILABLE', False)
    monkeypatch.setattr(deepseek_v41, 'core_version', '0.21.0')
    assert deepseek_v41._get_text_backend() is None


def test_text_backend_rejects_incompatible_modes(backend, monkeypatch):
    config = SimpleNamespace(language_model_only=True, mtp_num_layers=0, fp8_param=False)
    loader = SimpleNamespace(config=config)
    build = backend.DeepseekV41TextLoader.build_model
    with pytest.raises(NotImplementedError, match='single rank'):
        build(loader, post_process=False)
    monkeypatch.setattr(torch.distributed, 'get_world_size', lambda: 1)
    for name, value in [('language_model_only', False), ('mtp_num_layers', 1), ('fp8_param', True),
                        ('fp4_param', True)]:
        loader.config = SimpleNamespace(**{**vars(config), name: value})
        with pytest.raises(NotImplementedError):
            build(loader)
    loader.config = config
    monkeypatch.setenv('MCORE_BRIDGE_V41_FAKE_QAT', '1')
    with pytest.raises(NotImplementedError, match='dequantized'):
        build(loader)


def test_cropped_engram_uses_original_seed(backend):
    engram_hash = backend.engram_hash
    engram = SimpleNamespace(primes=torch.tensor([[3, 5]]), multipliers=torch.zeros(2, dtype=torch.long))
    model = SimpleNamespace(
        decoder=SimpleNamespace(layers=[SimpleNamespace(engram=engram)]),
        config=SimpleNamespace(engram_max_ngram_size=2, engram_compressed_vocab_size=256))
    text = dict(engram_layer_ids=[0], original_layer_ids=[3, 8], engram_num_embeddings=[8])
    backend._restore_engram_ids(model, text)
    assert tuple(engram.multipliers.tolist()) == engram_hash.engram_hash_multipliers(3, 2, 256)
    text['engram_num_embeddings'] = [9]
    with pytest.raises(ValueError, match='table size'):
        backend._restore_engram_ids(model, text)


def test_grouped_and_shared_expert_mappings(backend):
    bridge = backend.DeepSeekV41Bridge()
    bridge.hf_config = dict(num_hidden_layers=1, compress_ratios=[0], n_routed_experts=2)
    registry = bridge.mapping_registry()
    mlp = 'decoder.layers.1.inner_layer.mlp.'
    for path, suffix, name in [('experts', 'weight1', 'experts.1'), ('experts.local_experts.1', 'weight', 'experts.1'),
                               ('shared_experts', 'weight', 'shared_experts')]:
        gate_up = registry.megatron_to_hf_lookup(f'{mlp}{path}.linear_fc1.{suffix}').hf_param
        down = registry.megatron_to_hf_lookup(f'{mlp}{path}.linear_fc2.{suffix}').hf_param
        prefix = f'layers.0.ffn.{name}.'
        assert gate_up == {'gate': prefix + 'w1.weight', 'up': prefix + 'w3.weight'}
        assert down == prefix + 'w2.weight'


def test_compressed_yarn_fields(backend, monkeypatch):
    monkeypatch.setattr(backend.released_config, 'transformer_fields', lambda text: text['rope_scaling'])
    compressed = dict(factor=27, beta_fast=15, beta_slow=3, original_max_position_embeddings=8192)
    rope = dict(factor=1, compress=compressed)
    converted = backend._transformer_fields(SimpleNamespace(rope_scaling=rope))
    assert all(converted[k] == v for k, v in compressed.items())
    assert rope['factor'] == 1


@pytest.mark.parametrize('name,dtype,shape', [
    ('layers.0.attn.wq_a', torch.float8_e4m3fn, (2, 2)),
    ('layers.0.engram.embed', torch.float8_e4m3fn, (64, 2)),
    ('layers.1.ffn.experts.0.w1', torch.int8, (64, 4)),
])
def test_scale_ownership(backend, monkeypatch, name, dtype, shape):
    weight, scale = name + '.weight', name + '.scale'
    monkeypatch.setattr(backend.checkpoint_names, 'released_text_weight_names', lambda text: {weight})
    with pytest.raises(ValueError, match='Missing DeepSeek'):
        backend._validate_checkpoint({}, {})
    source = {weight: LazyTensor(torch.ones(64, 64).to(dtype))}
    with pytest.raises(ValueError, match='Missing scale'):
        backend._validate_checkpoint(source, {})
    source[scale] = LazyTensor(torch.ones(shape))
    with pytest.raises(ValueError, match='UE8M0'):
        backend._validate_checkpoint(source, {})
    source[scale] = LazyTensor(torch.ones(shape[::-1] + (1, )).to(torch.float8_e8m0fnu))
    with pytest.raises(ValueError, match='UE8M0'):
        backend._validate_checkpoint(source, {})
    source[scale] = LazyTensor(torch.ones(shape).to(torch.float8_e8m0fnu))
    backend._validate_checkpoint(source, {})
    source[weight] = LazyTensor(torch.ones(64, 64, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match='Unexpected'):
        backend._validate_checkpoint(source, {})
