# Copyright (c) ModelScope Contributors. All rights reserved.
"""CUDA model-parallel context shared by model tests."""
import os
import pytest
import torch
import uuid
from contextlib import contextmanager


@contextmanager
def parallel_context(tp=1, pp=1, ep=1, cp=1):
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    if not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    expected_world_size = tp * pp * cp * ep
    if world_size != expected_world_size:
        pytest.skip(f'requires world size {expected_world_size}')
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    torch.cuda.set_device(local_rank)
    if world_size == 1:
        init_method = f'file:///tmp/mcore-bridge-{uuid.uuid4().hex}'
        torch.distributed.init_process_group('nccl', init_method=init_method, rank=0, world_size=1)
    elif not torch.distributed.is_initialized():
        # Distributed cases share the default group so a stale Gloo address is not reused from the
        # env:// rendezvous.
        torch.distributed.init_process_group('nccl')
    # The teardown covers the setup as well: a failure in initialize_model_parallel used to leave
    # the default group behind, so every later init raised "process group twice".
    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            expert_model_parallel_size=ep,
            expert_tensor_parallel_size=1,
            context_parallel_size=cp,
        )
        from megatron.core.process_groups_config import ProcessGroupCollection
        pg = ProcessGroupCollection.use_mpu_process_groups()
        assert pg.tp.size() == tp and pg.pp.size() == pp and pg.ep.size() == ep
        assert pg.cp.size() == parallel_state.get_context_parallel_world_size() == cp
        model_parallel_cuda_manual_seed(123)
        yield
    finally:
        if parallel_state.model_parallel_is_initialized():
            if world_size > 1:
                torch.distributed.barrier()
            parallel_state.destroy_model_parallel()
        from mcore_bridge.bridge import gpt_bridge
        gpt_bridge.EP_PP_GROUP = gpt_bridge.EP_PP_RANK = gpt_bridge.EP_PP_SIZE = None
        if world_size == 1 and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
