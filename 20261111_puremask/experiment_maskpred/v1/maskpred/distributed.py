"""Rank-local NCCL initialization and synchronized, rank-zero file operations."""
import os
from datetime import timedelta
import torch
import torch.distributed as dist


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def primary_call(function):
    """All ranks participate; propagate primary IO failures instead of hanging peers."""
    result = [None]
    if rank() == 0:
        try:
            result[0] = (True, function())
        except Exception as exc:
            if world_size() == 1:
                raise
            result[0] = (False, f'{type(exc).__name__}: {exc}')
    if world_size() > 1:
        dist.broadcast_object_list(result, src=0)
    ok, value = result[0]
    if not ok:
        raise RuntimeError(value)
    return value


def init_nccl():
    """Handoff order: enumerate -> bind local GPU -> initialize NCCL."""
    local_rank = int(os.environ.get('LOCAL_RANK', '-1'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if world != 2 or local_rank not in (0, 1):
        raise RuntimeError('Formal training requires torchrun --nproc_per_node=2 (NCCL)')
    visible = torch.cuda.device_count()
    if visible != 2:
        raise RuntimeError(f'Exactly two visible GPUs are required, got {visible}; set CUDA_VISIBLE_DEVICES')
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl', timeout=timedelta(minutes=30))
    device = torch.device('cuda', local_rank)
    print(f'DDP rank={rank()} local_rank={local_rank} world={world} backend=nccl '
          f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")} '
          f'device={device} name={torch.cuda.get_device_name(device)}', flush=True)
    return device


def close():
    if dist.is_initialized():
        dist.destroy_process_group()
