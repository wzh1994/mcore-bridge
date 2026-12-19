# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from types import SimpleNamespace

from mcore_bridge.model.mm_gpts.deepseek_v41_text import _expert_weights, _restore_engram_ids, _source_pair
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


def test_cropped_engram_uses_original_seed():
    engram_hash = pytest.importorskip('megatron.bridge.models.deepseek.deepseek_v41.modeling.engram_hash')
    engram = SimpleNamespace(primes=torch.tensor([[3, 5]]), multipliers=torch.zeros(2, dtype=torch.long))
    model = SimpleNamespace(
        decoder=SimpleNamespace(layers=[SimpleNamespace(engram=engram)]),
        config=SimpleNamespace(engram_max_ngram_size=2, engram_compressed_vocab_size=256))
    text = dict(engram_layer_ids=[0], original_layer_ids=[3, 8], engram_num_embeddings=[8])
    _restore_engram_ids(model, text)
    assert tuple(engram.multipliers.tolist()) == engram_hash.engram_hash_multipliers(3, 2, 256)
    text['engram_num_embeddings'] = [9]
    with pytest.raises(ValueError, match='table size'):
        _restore_engram_ids(model, text)


def test_grouped_and_shared_expert_views():
    shared = SimpleNamespace(linear_fc1=torch.nn.Linear(4, 8), linear_fc2=torch.nn.Linear(4, 4))
    experts = SimpleNamespace(
        linear_fc1=SimpleNamespace(weight0=torch.arange(32).view(8, 4)),
        linear_fc2=SimpleNamespace(weight0=torch.ones(4, 4)))
    mlp = SimpleNamespace(experts=experts, shared_experts=shared)
    routed, common = _expert_weights(mlp, 1)
    assert routed[0] == 'experts.0'
    assert common[0] == 'shared_experts'
    assert common[1] is shared.linear_fc1.weight
    assert common[2] is shared.linear_fc2.weight
    gate, up = routed[1].chunk(2)
    assert gate[0, 0] == 0 and up[0, 0] == 16
    assert routed[2] is experts.linear_fc2.weight0


@pytest.mark.parametrize('name,dtype,shape', [
    ('layers.0.attn.wq_a', torch.float8_e4m3fn, (2, 2)),
    ('layers.0.engram.embed', torch.float8_e4m3fn, (64, 2)),
    ('layers.1.ffn.experts.0.w1', torch.int8, (64, 4)),
])
def test_scale_ownership(name, dtype, shape):
    pytest.importorskip('megatron.bridge.models.deepseek.deepseek_v41.modeling.checkpoint_io')
    weight, scale = name + '.weight', name + '.scale'
    source = {weight: LazyTensor(torch.ones(64, 64).to(dtype))}
    with pytest.raises(ValueError, match='Missing scale'):
        _source_pair(source, weight, 'cpu')
    source[scale] = LazyTensor(torch.ones(shape))
    with pytest.raises(ValueError, match='UE8M0'):
        _source_pair(source, weight, 'cpu')
    source[scale] = LazyTensor(torch.ones(shape[::-1] + (1, )).to(torch.float8_e8m0fnu))
    with pytest.raises(ValueError, match='UE8M0'):
        _source_pair(source, weight, 'cpu')
    source[scale] = LazyTensor(torch.ones(shape).to(torch.float8_e8m0fnu))
    assert _source_pair(source, weight, 'cpu').keys() == source.keys()
