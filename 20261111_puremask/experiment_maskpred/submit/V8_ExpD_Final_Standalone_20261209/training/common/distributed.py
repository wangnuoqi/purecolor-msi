"""Small distributed-training helpers shared by V8 experiments."""
from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist


def initialize(device_override=None):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        rank_id = int(os.environ["RANK"])
        visible = torch.cuda.device_count()
        if visible < int(os.environ["LOCAL_WORLD_SIZE"]) or not 0 <= local_rank < visible:
            raise RuntimeError(f"Rank {rank_id} cannot bind local CUDA device {local_rank} "
                               f"with {visible} visible devices")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        # Verify the rank-local CUDA context before entering NCCL collectives.
        try:
            torch.empty(1, device=device)
        except RuntimeError as error:
            raise RuntimeError(f"Rank {rank_id} could not allocate on {device} before NCCL") from error
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
        print(f"DDP backend=nccl rank={rank_id} local_rank={local_rank} world={world} "
              f"device={device} name={torch.cuda.get_device_name(device)}", flush=True)
        return device
    if device_override:
        return torch.device(device_override)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def primary_call(function):
    result = [None]
    if rank() == 0:
        try:
            result[0] = (True, function())
        except Exception as error:
            if world_size() == 1:
                raise
            result[0] = (False, f"{type(error).__name__}: {error}")
    if world_size() > 1:
        dist.broadcast_object_list(result, src=0)
    if not result[0][0]:
        raise RuntimeError(result[0][1])
    return result[0][1]


def indices(length, seed, epoch, rank_id, world, *, shuffle=True, equalize=False):
    if length < 0 or world < 1 or not 0 <= rank_id < world:
        raise ValueError("Invalid distributed sampler parameters")
    if shuffle:
        generator = torch.Generator().manual_seed(seed + epoch)
        values = torch.randperm(length, generator=generator).tolist()
    else:
        values = list(range(length))
    if equalize and values:
        per_rank = (len(values) + world - 1) // world
        total = per_rank * world
        values = (values * ((total + len(values) - 1) // len(values)))[:total]
    return values[rank_id::world]


def close():
    if dist.is_initialized():
        dist.destroy_process_group()
