# Copyright (c) ModelScope Contributors. All rights reserved.
"""Exercise model assembly and forward/backward across Megatron Core releases."""
import pytest
import torch
from parallel_utils import parallel_context
from transformers import CONFIG_MAPPING, AutoConfig

from mcore_bridge.config import ModelConfig
from mcore_bridge.config.parser import hf_to_mcore_config
from mcore_bridge.model.register import get_mcore_model

_TE_ATTN_ENV_VARS = ('NVTE_FLASH_ATTN', 'NVTE_FUSED_ATTN', 'NVTE_UNFUSED_ATTN')


@pytest.fixture(autouse=True)
def _isolate_te_attention_backend(monkeypatch):
    """Keep Megatron's process-wide attention backend selection local to each test."""
    for variable in _TE_ATTN_ENV_VARS:
        monkeypatch.delenv(variable, raising=False)


# Keep all dimensions small enough for one GPU. Exercise the text stack of composite models.
_GDN = dict(
    head_dim=64,
    linear_num_key_heads=4,
    linear_num_value_heads=4,
    linear_key_head_dim=64,
    linear_value_head_dim=64,
    linear_conv_kernel_dim=4,
    full_attention_interval=2,
    layer_types=['linear_attention', 'full_attention'])
_MOE = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=128)
_SHARED_MOE = dict(**_MOE, shared_expert_intermediate_size=128)
_ROUTED = dict(
    n_routed_experts=4,
    n_shared_experts=1,
    num_experts_per_tok=2,
    moe_intermediate_size=128,
    n_group=1,
    topk_group=1,
    first_k_dense_replace=1,
    routed_scaling_factor=1.0)
_MLA = dict(
    num_key_value_heads=4, q_lora_rank=64, kv_lora_rank=64, qk_nope_head_dim=64, qk_rope_head_dim=64, v_head_dim=64)
_DSA = dict(**_ROUTED, **_MLA, index_topk=16, index_head_dim=128, index_n_heads=4)
_GEMMA = dict(
    head_dim=64,
    global_head_dim=128,
    num_global_key_value_heads=2,
    sliding_window=32,
    layer_types=['sliding_attention', 'full_attention'])

_LANGUAGE_MODELS = dict(
    llama={},
    qwen2={},
    qwen3=dict(head_dim=64),
    glm4=dict(head_dim=64),
    ernie4_5={},
    internlm3=dict(head_dim=64),
    qwen2_moe=_SHARED_MOE,
    qwen3_moe=dict(**_MOE, head_dim=64),
    olmoe=dict(num_experts=4, num_experts_per_tok=2, intermediate_size=128),
    minimax_m2=dict(num_local_experts=4, num_experts_per_tok=2, intermediate_size=128, head_dim=64),
    gpt_oss=dict(num_local_experts=4, num_experts_per_tok=2, intermediate_size=128, sliding_window=32),
    ernie4_5_moe=dict(
        moe_num_experts=4,
        moe_k=2,
        moe_intermediate_size=128,
        moe_num_shared_experts=1,
        moe_layer_start_index=1,
        moe_layer_end_index=1),
    dots1=dict(**_ROUTED, head_dim=64),
    hy_v3=dict(**_MOE, head_dim=64, num_shared_experts=1, first_k_dense_replace=1),
    glm4_moe=_ROUTED,
    glm4_moe_lite=dict(**_ROUTED, **_MLA),
    deepseek_v2=dict(**_ROUTED, **_MLA),
    deepseek_v3=dict(**_ROUTED, **_MLA),
    deepseek_v32=_DSA,
    glm_moe_dsa=_DSA,
    qwen3_next=dict(**_GDN, **_SHARED_MOE),
    bailing_hybrid=dict(
        **_MLA,
        num_experts=4,
        num_shared_experts=1,
        num_experts_per_token=2,
        moe_intermediate_size=128,
        num_expert_group=1,
        topk_group=1,
        first_k_dense_replace=1,
        layer_group_size=2,
        group_norm_size=4,
        linear_head_dim=64,
        linear_num_heads=4),
)
_TEXT_BACKBONES = dict(
    qwen3_5=_GDN,
    qwen3_5_moe=dict(**_GDN, **_SHARED_MOE),
    qwen2_vl={},
    qwen2_5_vl={},
    qwen3_vl=dict(head_dim=64),
    qwen3_vl_moe=dict(**_MOE, head_dim=64),
    glm4v=dict(head_dim=64),
    glm4v_moe=_ROUTED,
    llama4=dict(
        num_hidden_layers=4,
        num_local_experts=4,
        num_experts_per_tok=1,
        intermediate_size=128,
        intermediate_size_mlp=512,
        head_dim=64,
        interleave_moe_layer_step=2),
    gemma4=dict(
        _GEMMA,
        num_hidden_layers=4,
        layer_types=['sliding_attention', 'full_attention'] * 2,
        num_kv_shared_layers=2,
        hidden_size_per_layer_input=32,
        vocab_size_per_layer_input=128),
    gemma4_unified=_GEMMA,
    internvl=dict(model_type='qwen2'),
)


def _config(name, with_image=False):
    if name in _LANGUAGE_MODELS or name in _TEXT_BACKBONES:
        options = dict(
            vocab_size=128,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=False)
        if with_image:
            options.update(_TEXT_BACKBONES[name])
            deepstack = name.startswith('qwen3_vl')
            if deepstack:
                options['rope_parameters'] = dict(
                    rope_type='default', rope_theta=5000000., mrope_section=[12, 10, 10], mrope_interleaved=True)
            vision = dict(
                depth=2,
                hidden_size=64,
                intermediate_size=128,
                num_heads=4,
                patch_size=4,
                temporal_patch_size=2,
                out_hidden_size=256,
                spatial_merge_size=2,
                num_position_embeddings=64,
                deepstack_visual_indexes=[0] if deepstack else [])
            hf = AutoConfig.for_model(
                name, text_config=options, vision_config=vision, image_token_id=126, video_token_id=127)
        elif name in _TEXT_BACKBONES:
            options.update(_TEXT_BACKBONES[name])
            hf = AutoConfig.for_model(name, text_config=options)
        else:
            options.update(_LANGUAGE_MODELS[name])
            hf = AutoConfig.for_model(name, **options)
        values = hf_to_mcore_config(hf)
        values['language_model_only'] = name in _TEXT_BACKBONES and not with_image
        values['mtp_num_layers'] = None
    elif name == 'deepseek_v4':
        hf = AutoConfig.for_model(
            'deepseek_v4',
            vocab_size=128,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=32,
            qk_rope_head_dim=16,
            q_lora_rank=64,
            o_lora_rank=32,
            o_groups=2,
            moe_intermediate_size=128,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            num_hash_layers=0,
            hc_mult=2,
            hc_sinkhorn_iters=4,
            sliding_window=32,
            compress_ratios=[0, 0],
            index_head_dim=32,
            index_n_heads=4,
            index_topk=8,
            max_position_embeddings=256,
            norm_topk_prob=True,
            scoring_func='sqrtsoftplus',
            routed_scaling_factor=1.5,
            swiglu_limit=10.0,
            tie_word_embeddings=False,
        )
        values = hf_to_mcore_config(hf)
        values['mtp_num_layers'] = None
    else:
        from mcore_bridge.config.parser import squared_relu
        values = dict(
            hf_model_type='nemotron_h',
            llm_model_type='nemotron_h',
            mcore_model_type='nemotron_h',
            num_layers=4,
            hidden_size=256,
            ffn_hidden_size=512,
            num_attention_heads=4,
            num_query_groups=2,
            padded_vocab_size=128,
            max_position_embeddings=256,
            hybrid_layer_pattern='M*-E',
            is_hybrid_model=True,
            position_embedding_type='none',
            mamba_num_heads=8,
            mamba_head_dim=64,
            mamba_num_groups=1,
            mamba_state_dim=16,
            num_moe_experts=4,
            moe_ffn_hidden_size=128,
            moe_shared_expert_intermediate_size=128,
            swiglu=False,
            gated_linear_unit=False,
            activation_func=squared_relu,
            add_qkv_bias=False,
            moe_router_load_balancing_type='none',
        )
    values.update(
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        bf16=True,
        perform_initialization=True,
        use_cpu_initialization=False,
        overlap_p2p_comm=False)
    return ModelConfig(**values)


@pytest.mark.parametrize('name', [*_LANGUAGE_MODELS, *_TEXT_BACKBONES, 'deepseek_v4', 'nemotron_h'])
def test_other_model_forward_backward(name):
    from megatron.core.transformer.module import Float16Module
    from megatron.core.utils import get_attr_wrapped_model

    if name == 'deepseek_v4':
        from mcore_bridge.model.gpts.deepseek_v4 import McoreDSv4HybridSelfAttention
        if McoreDSv4HybridSelfAttention is object:
            pytest.skip('requires Core with DeepSeek V4 hybrid attention')
    elif name == 'nemotron_h':
        from megatron.core.ssm.mamba_mixer import HAVE_MAMBA_SSM
        if not HAVE_MAMBA_SSM:
            pytest.skip('requires the optional mamba-ssm dependency')
    elif name not in CONFIG_MAPPING and name not in {'qwen3', 'qwen3_5'}:
        pytest.skip(f'transformers has no {name} config')

    with parallel_context():
        config = _config(name)
        if config.experimental_attention_variant == 'dsa':
            from mcore_bridge.model.register import _build_experimental_layer_specs
            if _build_experimental_layer_specs is None:
                with pytest.raises(NotImplementedError, match='megatron-core >= 0.19'):
                    get_mcore_model(config)
                return
            pytest.importorskip('fast_hadamard_transform')
        model = get_mcore_model(config)[0].cuda().train()
        wrapped = Float16Module(config, model)
        assert get_attr_wrapped_model(wrapped, 'get_input_tensor', return_model_obj=True) is model
        assert get_attr_wrapped_model(wrapped, 'vp_stage') == model.vp_stage
        tokens = torch.randint(1, 128, (1, 64), device='cuda')
        positions = torch.arange(64, device='cuda')[None]
        # CompressedSparseAttention supports only an implicit causal mask (or packed input).
        mask = (None if config.experimental_attention_variant in {'dsa', 'dsv4_hybrid'} else torch.triu(
            torch.ones(1, 1, 64, 64, dtype=torch.bool, device='cuda'), diagonal=1))
        logits = wrapped(tokens, positions, mask)
        assert logits.shape == (1, 64, 128)
        assert torch.isfinite(logits).all()
        logits.float().square().mean().backward()
        grads = [param.grad for param in model.parameters() if param.grad is not None]
        assert grads and all(torch.isfinite(grad).all() for grad in grads)
        assert any(grad.count_nonzero() for grad in grads)
        if config.num_moe_experts:
            assert any('.experts.' in key and param.grad is not None and param.grad.count_nonzero()
                       for key, param in model.named_parameters())
        if config.experimental_attention_variant == 'gated_delta_net':
            from mcore_bridge.model.modules.gated_delta_net import GatedDeltaNet
            projections = [module.out_proj.weight for module in model.modules() if isinstance(module, GatedDeltaNet)]
            assert projections and all(weight.grad is not None and weight.grad.count_nonzero()
                                       for weight in projections)


@pytest.mark.parametrize('name', ['qwen3_vl', 'qwen3_vl_moe', 'qwen3_5', 'qwen3_5_moe'])
def test_image_and_text_backward(name):
    from megatron.core.transformer.module import Float16Module

    with parallel_context():
        config = _config(name, with_image=True)
        model = get_mcore_model(config)[0].cuda().train()
        wrapped = Float16Module(config, model)
        tokens = torch.randint(1, 120, (1, 64), device='cuda')
        # A 4x4 grid of patches merges into a 2x2 image in the text stream.
        tokens[:, 4:8] = config.hf_config.image_token_id
        positions = torch.arange(64, device='cuda')[None]
        if config.position_embedding_type == 'mrope':
            positions = positions[None].expand(3, -1, -1).clone()
            positions[:, 0, 4:8] = torch.tensor([[4, 4, 4, 4], [4, 4, 5, 5], [4, 5, 4, 5]], device='cuda')
            positions[:, :, 8:] -= 2
        pixels = torch.randn(16, 3 * 2 * 4 * 4, device='cuda', dtype=torch.bfloat16)
        grid = torch.tensor([[1, 4, 4]], device='cuda')
        mask = torch.triu(torch.ones(1, 1, 64, 64, dtype=torch.bool, device='cuda'), diagonal=1)
        logits = wrapped(tokens, positions, mask, pixel_values=pixels, image_grid_thw=grid)
        assert logits.shape == (1, 64, 128)
        assert torch.isfinite(logits).all()
        logits.float().square().mean().backward()
        for tower in (model.visual, model.language_model):
            grads = [param.grad for param in tower.parameters() if param.grad is not None]
            assert all(torch.isfinite(grad).all() for grad in grads)
            assert any(grad.count_nonzero() for grad in grads)
