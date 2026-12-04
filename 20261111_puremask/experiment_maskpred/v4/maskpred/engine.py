"""Identical train/eval protocol for RGB, UV+hist and RGB+UV+hist."""
import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path
from PIL import Image

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from tqdm.auto import tqdm

from .config import Config
from .data import CombinedPairDataset, PairDataset, audit_dataset, distributed_indices, epoch_indices, same_native_sizes
from . import distributed
from .features import valid_pixels
from .models import ARCHITECTURE_REVISION, MaskPredictor, architecture_revision
from .relations import (relation_loss, relation_statistics, RELATION_STAT_FIELDS,
                        uv_instance_relation_loss)
from .objectives import (Metrics, exp_c_loss, masked_loss, selector_area_loss,
                         instance_group_loss, instance_presence_loss,
                         candidate_instance_loss, uv_instance_prototype_loss)

VARIANTS = ('rgb', 'uv', 'rgb_uv')


def _any_rank_flag(flag, device):
    value = torch.as_tensor(flag, device=device, dtype=torch.int32)
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.MAX)
    return bool(value.item())


def canonical_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def seed_everything(seed, device=None):
    random.seed(seed); np.random.seed(seed); torch.random.default_generator.manual_seed(seed)
    if device is not None and device.type == 'cuda':
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def pick_device(device=None):
    if device:
        return torch.device(device)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def build_model(variant, cfg):
    return MaskPredictor(variant, width=cfg.width, hist_bins=cfg.hist_bins,
                         hist_window=cfg.hist_window, hist_stride=cfg.hist_stride,
                         input_color_space=cfg.input_color_space,
                         candidate_slots=cfg.candidate_slots,
                         aggregation_temperature=cfg.aggregation_temperature,
                         color_relations=cfg.color_relations, relation_anchors=cfg.relation_anchors,
                         downsample_stages=cfg.downsample_stages,
                         candidate_mass_fraction_threshold=cfg.candidate_mass_fraction_threshold,
                         group_regions=cfg.group_regions, group_slots=cfg.group_slots,
                         uv_difference_fusion=cfg.uv_difference_fusion)


def collect_data_audits(cfg, check_pixels=True):
    """One primary-rank scan per source, reused throughout this startup."""
    audits = {'train': audit_dataset(cfg.split_csv, check_pixels, cfg.image_column),
              'additional_train': None, 'validation': None}
    if cfg.additional_train_csv:
        audits['additional_train'] = audit_dataset(
            cfg.additional_train_csv, check_pixels, cfg.additional_train_image_column)
    if cfg.validation_csv:
        audits['validation'] = audit_dataset(
            cfg.validation_csv, check_pixels, cfg.validation_image_column)
    return audits


def protocol(cfg, variant, execution=None, audits=None):
    data = cfg.normalized()
    # Variant is deliberately excluded: all three runs share the same data/training contract.
    data.pop('split_csv')
    if audits is None:
        audits = collect_data_audits(cfg, check_pixels=False)
    audit = audits['train']
    additional_train_audit = audits['additional_train']
    validation_audit = audits['validation']
    result = {'architecture_revision': architecture_revision(cfg.candidate_slots, cfg.color_relations, cfg.downsample_stages, cfg.group_regions, cfg.group_slots,
                                                              cfg.uv_difference_fusion),
            'config': data, 'split_sha256': audit['split_sha256'],
            'validation_manifest_sha256': validation_audit['split_sha256'] if validation_audit else None,
            'validation_file_stats_sha256': validation_audit['file_stats_sha256'] if validation_audit else None,
            'file_stats_sha256': audit['file_stats_sha256'],
            'manifest_sha256': audit['manifest_sha256'],
            'variant': variant, 'image_column': cfg.image_column,
            'loss': ('rgb_unique_mask_uv_instance_metric_fusion_v2' if cfg.group_regions else ('weighted_mean_mask_bce_dice_and_gated_relation_bce' if cfg.color_relations else ('exp_c_winner_masked_bce_plus_dice_and_winner_positive_candidate_aux'
                     if cfg.candidate_slots >= 2 else 'masked_bce_plus_dice_equal_weight'))),
            'validity': 'exclude_per_image_lowest_2pct_RGB_mean_and_RGB_mean_ge_0.98; invalid_rgb_zeroed_before_model'}
    if cfg.uv_difference_fusion:
        result['loss'] = 'rgb_mask_plus_uv_instance_difference_relation_plus_fused_mask'
    elif cfg.uv_relation_loss_weight > 0:
        result['loss'] = 'weighted_mean_mask_bce_dice_gated_relation_bce_and_direct_uv_bce'
    if additional_train_audit:
        result['additional_train_split_sha256'] = additional_train_audit['split_sha256']
        result['additional_train_file_stats_sha256'] = additional_train_audit['file_stats_sha256']
        result['additional_train_manifest_sha256'] = additional_train_audit['manifest_sha256']
    if execution is None and distributed.world_size() > 1:
        execution = {'world_size': distributed.world_size(), 'backend': str(torch.distributed.get_backend()),
                     'batch_size_scope': 'global', 'sampler': 'shared_permutation_strided_no_padding'}
    if execution is not None:
        result['execution'] = execution
    return result


def _loader(ds, cfg, shuffle=False, epoch=0, rank=0, world=1):
    if cfg.batch_size % world:
        raise ValueError(f'Global batch_size={cfg.batch_size} must be divisible by world_size={world}')
    if shuffle or world > 1:
        ds.set_epoch(epoch)
        indices = distributed_indices(len(ds), cfg.seed, epoch, rank, world, shuffle=shuffle)
        class FixedSampler(Sampler):
            def __iter__(self): return iter(indices)
            def __len__(self): return len(indices)
        sampler = FixedSampler()
    else:
        sampler = None
    return DataLoader(ds, batch_size=cfg.batch_size // world, shuffle=False, sampler=sampler,
                      num_workers=cfg.workers, pin_memory=False,
                      persistent_workers=cfg.workers > 0)


def _pass(model, loader, device, optimizer=None, scaler=None, amp=False, threshold=.5, grad_clip=1.,
          input_color_space='srgb', cfg=None,
          return_metrics=False, progress_desc=None):
    training = optimizer is not None
    model.train(training)
    metrics = Metrics(); loss_sum = 0.; samples = 0; skipped = 0
    consecutive_amp_overflows = 0
    component_sums = {}
    uv_supervised = (cfg is not None and cfg.uv_relation_loss_weight > 0
                     and not cfg.uv_difference_fusion)
    uv_totals = {name: 0. for name in RELATION_STAT_FIELDS} if uv_supervised else {}
    if cfg is not None and cfg.uv_difference_fusion:
        component_sums = {'mask_loss': 0., 'rgb_loss': 0., 'uv_relation_loss': 0.}
    if uv_supervised:
        # Identical reduction fields even on a rank with no eligible samples.
        component_sums = {'mask_loss': 0., 'relation_loss': 0., 'uv_relation_loss': 0.}
    # Live values are rank-local; the epoch summary below is reduced across ranks.
    with tqdm(loader, desc=progress_desc, unit='batch', dynamic_ncols=True,
              disable=distributed.rank() != 0 or not progress_desc, mininterval=.5) as progress:
        for batch_index, batch in enumerate(progress):
            rgb = batch['rgb'].to(device, non_blocking=True)
            target = batch['target'].to(device, non_blocking=True)
            instance_ids = batch.get('instance_ids')
            if instance_ids is not None: instance_ids = instance_ids.to(device, non_blocking=True)
            # The data-only control must retain Exp-D's binary relation target;
            # instance-aware supervision is enabled only for the enhanced run.
            relation_instance_ids = (instance_ids if cfg.selector_loss_weight > 0 else None)
            valid = valid_pixels(rgb, input_color_space)
            eligible = int(valid.flatten(1).any(1).sum())
            global_eligible = eligible
            if training and torch.distributed.is_initialized():
                count = torch.tensor(eligible, device=device, dtype=torch.int64)
                torch.distributed.all_reduce(count)
                global_eligible = int(count.item())
            if not global_eligible:
                progress.set_postfix(skipped=skipped + len(rgb), refresh=False)
                skipped += len(rgb)
                if not training: metrics.skipped += len(rgb)
                continue
            if training: optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                with torch.autocast(device_type=device.type, enabled=amp and device.type == 'cuda'):
                    outputs = model(rgb)
                if isinstance(outputs, dict) and 'uv_embedding' in outputs and cfg.group_regions:
                    logits = outputs['max_logits']
                    mask_term = masked_loss(logits, target, valid)
                    pure_term = masked_loss(outputs['pure_logits'], target, valid)
                    uv_gate_term = masked_loss(outputs['uv_gate_logits'], target, valid)
                    uv_instance_term = uv_instance_prototype_loss(
                        outputs['uv_embedding'], instance_ids, valid)
                    loss = (mask_term + cfg.pure_aux_weight * pure_term
                            + cfg.uv_gate_loss_weight * uv_gate_term
                            + cfg.uv_instance_loss_weight * uv_instance_term
                            ) / (1 + cfg.pure_aux_weight + cfg.uv_gate_loss_weight + cfg.uv_instance_loss_weight)
                    component_sums['mask_loss'] = component_sums.get('mask_loss', 0.) + float(mask_term.detach()) * eligible
                    component_sums['pure_loss'] = component_sums.get('pure_loss', 0.) + float(pure_term.detach()) * eligible
                    component_sums['uv_gate_loss'] = component_sums.get('uv_gate_loss', 0.) + float(uv_gate_term.detach()) * eligible
                    component_sums['uv_instance_loss'] = component_sums.get('uv_instance_loss', 0.) + float(uv_instance_term.detach()) * eligible
                elif isinstance(outputs, dict) and 'uv_pair_logits' in outputs:
                    logits = outputs['max_logits']
                    fused_term = masked_loss(outputs['max_logits'], target, valid)
                    rgb_term = masked_loss(outputs['rgb_logits'], target, valid)
                    uv_term = uv_instance_relation_loss(
                        outputs['uv_pair_logits'], outputs['uv_pair_indices'],
                        outputs['uv_pair_valid'], instance_ids)
                    loss = (fused_term + cfg.uv_rgb_aux_weight * rgb_term
                            + cfg.uv_relation_loss_weight * uv_term) / (
                                1 + cfg.uv_rgb_aux_weight + cfg.uv_relation_loss_weight)
                    component_sums.update({
                        'mask_loss': component_sums.get('mask_loss', 0.) + float(fused_term.detach()) * eligible,
                        'rgb_loss': component_sums.get('rgb_loss', 0.) + float(rgb_term.detach()) * eligible,
                        'uv_relation_loss': component_sums.get('uv_relation_loss', 0.) + float(uv_term.detach()) * eligible,
                    })
                elif isinstance(outputs, dict) and 'relation_logits' in outputs:
                    logits = outputs['max_logits']
                    mask_term = masked_loss(logits, target, valid)
                    relation_term = relation_loss(
                        outputs['relation_logits'], outputs['relation_indices'], target, valid, relation_instance_ids)
                    selector_term = selector_area_loss(outputs, target, valid)
                    loss = (mask_term + cfg.relation_loss_weight * relation_term + cfg.selector_loss_weight * selector_term) / (1 + cfg.relation_loss_weight + cfg.selector_loss_weight)
                    if uv_supervised:
                        uv_term = relation_loss(
                            outputs['uv_relation_logits'], outputs['relation_indices'], target, valid, relation_instance_ids)
                        loss = (mask_term + cfg.relation_loss_weight * relation_term
                                + cfg.uv_relation_loss_weight * uv_term
                                + cfg.selector_loss_weight * selector_term) / (
                                    1 + cfg.relation_loss_weight + cfg.uv_relation_loss_weight + cfg.selector_loss_weight)
                        component_sums['uv_relation_loss'] += float(uv_term.detach()) * eligible
                        batch_stats = relation_statistics(
                            outputs['uv_relation_logits'], outputs['relation_indices'], target, valid, relation_instance_ids)
                        for name, value in batch_stats.items():
                            uv_totals[name] += value
                elif isinstance(outputs, dict):
                    if cfg is None:
                        raise ValueError('Exp-C outputs require the training config')
                    logits = outputs['max_logits']
                    loss, _loss_components = exp_c_loss(
                        outputs, target, valid,
                        pure_aux_weight=cfg.pure_aux_weight,
                        group_compact_weight=cfg.group_compact_weight,
                    )
                else:
                    logits = outputs
                    loss = masked_loss(logits, target, valid)
                loss_is_bad = not torch.isfinite(loss).all()
                if _any_rank_flag(loss_is_bad, device):
                    raise FloatingPointError(
                        f'Non-finite loss at batch {batch_index} on at least one rank; '
                        f'rank={distributed.rank()} local_loss={loss.detach().float().item()}')
                if isinstance(outputs, dict) and 'relation_logits' in outputs:
                    for name, term in (('mask_loss', mask_term), ('relation_loss', relation_term)):
                        component_sums[name] = component_sums.get(name, 0.) + float(term.detach()) * eligible
                report_loss = loss.detach()
                if training:
                    if torch.distributed.is_initialized():
                        loss = loss * (eligible * torch.distributed.get_world_size() / global_eligible)
                    if scaler and scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        bad_grad = not torch.isfinite(grad_norm)
                        if _any_rank_flag(bad_grad, device):
                            consecutive_amp_overflows += 1
                        else:
                            consecutive_amp_overflows = 0
                        scaler.step(optimizer); scaler.update()
                        overflow_streak = torch.tensor(consecutive_amp_overflows, device=device,
                                                       dtype=torch.int32)
                        if torch.distributed.is_initialized():
                            torch.distributed.all_reduce(
                                overflow_streak, op=torch.distributed.ReduceOp.MAX)
                        consecutive_amp_overflows = int(overflow_streak.item())
                        if consecutive_amp_overflows >= 8:
                            raise FloatingPointError(
                                f'{consecutive_amp_overflows} consecutive AMP gradient overflows '
                                f'by batch {batch_index}; rank={distributed.rank()} '
                                f'grad_norm={grad_norm.item()} amp_scale={scaler.get_scale()}')
                    else:
                        loss.backward()
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        bad_grad = not torch.isfinite(grad_norm)
                        if _any_rank_flag(bad_grad, device):
                            raise FloatingPointError(
                                f'Non-finite gradient norm at batch {batch_index}; '
                                f'rank={distributed.rank()} local_grad_norm={grad_norm.item()}')
                        optimizer.step()
                    bad_parameter = torch.zeros((), device=device, dtype=torch.bool)
                    for parameter in model.parameters():
                        bad_parameter |= ~torch.isfinite(parameter).all()
                    if _any_rank_flag(bad_parameter, device):
                        raise FloatingPointError(
                            f'Non-finite model parameter after optimizer step at batch {batch_index}; '
                            f'rank={distributed.rank()}')
            loss_sum += float(report_loss) * eligible; samples += eligible
            skipped += len(rgb) - eligible
            if not training: metrics.update(logits.detach(), target, valid, threshold)
            if distributed.rank() == 0 and progress_desc:
                status = {'loss_r0': f'{loss_sum / max(1, samples):.4f}'}
                if training:
                    status['lr'] = f"{optimizer.param_groups[0]['lr']:.2g}"
                elif metrics.count:
                    status['IoU_r0'] = f'{metrics.iou_sum / metrics.count:.4f}'
                progress.set_postfix(status, refresh=False)
    result = metrics.compute() if not training else {}
    for name, total in component_sums.items():
        result[name] = total / max(1, samples)
    result['loss'] = loss_sum / max(1, samples)
    result['eligible_samples'] = samples
    result['invalid_samples'] = skipped
    if uv_supervised:
        result.update({'uv_' + name: value for name, value in uv_totals.items()})
        _finalize_uv_statistics(result)
    return (result, metrics) if return_metrics else result


def _finalize_uv_statistics(result):
    if 'uv_positive_pair_count' not in result:
        return result
    for label, error in (('positive', 'reject'), ('negative', 'pass')):
        count = int(result['uv_' + label + '_pair_count'])
        result['uv_' + label + '_pair_count'] = count
        result['uv_' + label + '_mean'] = (
            result['uv_' + label + '_probability_sum'] / count if count else None)
        result['uv_' + label + '_' + error + '_rate'] = (
            result['uv_' + label + '_' + error + '_count'] / count if count else None)
    return result


def _reduce_result(result, device, metrics=None):
    if not torch.distributed.is_initialized():
        return _finalize_uv_statistics({**result, **metrics.compute()} if metrics is not None else result)
    if metrics is not None:
        values = torch.tensor([metrics.iou_sum, metrics.area_sum, metrics.precision_sum,
                               metrics.recall_sum, metrics.count, metrics.skipped],
                              dtype=torch.float64, device=device)
        torch.distributed.all_reduce(values)
        (metrics.iou_sum, metrics.area_sum, metrics.precision_sum,
         metrics.recall_sum) = values[:4].tolist()
        metrics.count, metrics.skipped = (int(x) for x in values[4:].tolist())
        result = _reduce_result(result, device)
        return {**result, **metrics.compute()}
    for name in ('mask_loss', 'rgb_loss', 'relation_loss', 'uv_relation_loss'):
        if name in result:
            component = torch.tensor([result[name] * result['eligible_samples'], result['eligible_samples']],
                                     dtype=torch.float64, device=device)
            torch.distributed.all_reduce(component)
            result[name] = (component[0] / component[1].clamp_min(1)).item()
    if 'uv_positive_pair_count' in result:
        fields = ['uv_' + name for name in RELATION_STAT_FIELDS]
        totals = torch.tensor([result[name] for name in fields], dtype=torch.float64, device=device)
        torch.distributed.all_reduce(totals)
        result.update(zip(fields, totals.tolist()))
    values = torch.tensor([result['loss'] * result['eligible_samples'], result['eligible_samples'],
                           result['invalid_samples']], dtype=torch.float64, device=device)
    torch.distributed.all_reduce(values)
    result['loss'] = (values[0] / values[1]).item() if values[1] else 0.
    result['eligible_samples'] = int(values[1].item())
    result['invalid_samples'] = int(values[2].item())
    return _finalize_uv_statistics(result)


def _save_checkpoint(checkpoint, path):
    temporary = path.with_suffix('.pt.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def train(cfg, variant, output_dir, device=None, resume=False, overwrite=False,
          stop_after_epoch=None, audits=None):
    if variant not in VARIANTS: raise ValueError(variant)
    device = pick_device(device)
    rank, world = distributed.rank(), distributed.world_size()
    seed_everything(cfg.seed + rank, device)
    if world > 1 and torch.distributed.get_backend() == 'nccl' and (device.type != 'cuda' or device.index != int(os.environ['LOCAL_RANK'])):
        raise ValueError('Each DDP process must use the CUDA device selected by LOCAL_RANK')
    if cfg.batch_size % world:
        raise ValueError('Global batch size must be divisible by DDP world size')
    if cfg.pin_memory:
        raise ValueError('v1 WSL training requires pin_memory=False in the shared config')
    out = Path(output_dir)
    if overwrite and resume:
        raise ValueError('overwrite and resume cannot be combined')
    if audits is None:
        audits = distributed.primary_call(lambda: collect_data_audits(cfg))
    p = distributed.primary_call(lambda: protocol(cfg, variant, audits=audits))
    phash = canonical_hash({k:v for k,v in p.items() if k != 'variant'})

    def prepare_run():
        if overwrite and out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        if resume:
            previous = torch.load(out/'latest.pt', map_location='cpu', weights_only=False)
            if previous['protocol_hash'] != phash or previous['variant'] != variant:
                raise ValueError('Resume protocol mismatch; original run files were preserved')
            if previous.get('ddp_world_size', 1) != world:
                raise ValueError('Cannot resume with a different DDP world size')
        elif any(out.iterdir()):
            allowed_incomplete = {'protocol.json', 'data_audit.json', 'environment.json'}
            existing = {path.name for path in out.iterdir()}
            if (existing - allowed_incomplete or (out/'latest.pt').exists()
                    or (out/'best.pt').exists() or (out/'history.jsonl').exists()):
                raise FileExistsError(f'{out} is not empty; use --resume or another output directory')
        print(f'{variant}: reusing completed startup data audit.', flush=True)
        audit = audits['train']
        if len(audit['sizes']) != 1:
            raise ValueError('v1 requires one native image size per dataset; no padding or resizing is applied')
        additional_train_audit = audits['additional_train']
        if cfg.additional_train_csv:
            if len(additional_train_audit['sizes']) != 1 or not same_native_sizes(
                    audit['sizes'], additional_train_audit['sizes']):
                raise ValueError('Training sources must share native dimensions; no resizing is applied')
        validation_audit = audits['validation']
        if cfg.validation_csv:
            if len(validation_audit['sizes']) != 1 or not same_native_sizes(
                    validation_audit['sizes'], audit['sizes']):
                raise ValueError('Validation images must match training native size; no resizing is applied')
        (out/'protocol.json').write_text(json.dumps({**p, 'protocol_hash': phash}, indent=2)+'\n')
        audit_record = {'train': audit, 'validation': validation_audit}
        if additional_train_audit:
            audit_record['additional_train'] = additional_train_audit
        (out/'data_audit.json').write_text(json.dumps(audit_record, indent=2)+'\n')

    distributed.primary_call(prepare_run)
    ck = torch.load(out/'latest.pt', map_location=device, weights_only=False) if resume else None
    train_datasets = [PairDataset(cfg.split_csv, 'train', cfg.seed, augment=True,
                                  image_column=cfg.image_column, check_files=False)]
    if cfg.additional_train_csv:
        train_datasets.append(PairDataset(
            cfg.additional_train_csv, 'train', cfg.seed, augment=True,
            image_column=cfg.additional_train_image_column, check_files=False))
    train_ds = (train_datasets[0] if len(train_datasets) == 1
                else CombinedPairDataset(train_datasets))
    val_ds = PairDataset(cfg.validation_csv or cfg.split_csv, 'val', cfg.seed, augment=False,
                         image_column=cfg.validation_image_column or cfg.image_column,
                         check_files=False)
    if len(train_ds) % world:
        raise ValueError('Training size must divide evenly across DDP ranks (no duplicated/dropped samples)')
    model = build_model(variant, cfg).to(device)
    if world > 1:
        options = {'device_ids':[device.index], 'output_device':device.index} if device.type == 'cuda' else {}
        model = torch.nn.parallel.DistributedDataParallel(model, broadcast_buffers=False, **options)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.min_learning_rate)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg.amp and device.type == 'cuda')
    start = 0; best = -float('inf'); history_path = out/'history.jsonl'
    if resume:
        base_model = model.module if hasattr(model, 'module') else model
        base_model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler'])
        start = ck['epoch'] + 1; best = ck['best_iou']
        if ck.get('ddp_world_size', 1) != world:
            raise ValueError('Cannot resume with a different DDP world size')
        rng = ck['rng_by_rank'][rank]
        torch.set_rng_state(rng['torch'].cpu()); np.random.set_state(rng['numpy']); random.setstate(rng['python'])
        if device.type == 'cuda' and rng.get('cuda') is not None:
            torch.cuda.set_rng_state(rng['cuda'].cpu(), device)
    elif (out/'latest.pt').exists():
        raise FileExistsError(f"{out/'latest.pt'} exists; pass --resume or choose another output")
    if resume:
        def trim_history():
            if not history_path.exists(): return
            history = [json.loads(line) for line in history_path.read_text().splitlines() if line]
            history_path.write_text(''.join(json.dumps(row)+'\n' for row in history if row['epoch'] < start))
        distributed.primary_call(trim_history)
        if world > 1: torch.distributed.barrier()
    base_model = model.module if hasattr(model, 'module') else model
    environment = {
        'torch': torch.__version__, 'numpy': np.__version__, 'device': str(device),
        'cpu_threads': torch.get_num_threads(), 'cuda': torch.version.cuda,
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'parameters': sum(p.numel() for p in base_model.parameters()),
        'ddp_world_size': world, 'global_batch_size': cfg.batch_size,
        'per_rank_batch_size': cfg.batch_size // world, 'backend': str(torch.distributed.get_backend()) if world > 1 else None,
        'physical_gpu_ids': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'pin_memory': False}
    distributed.primary_call(lambda: (out/'environment.json').write_text(json.dumps(environment, indent=2)+'\n'))
    for epoch in range(start, cfg.epochs):
        t0 = time.perf_counter()
        used_lr = optimizer.param_groups[0]['lr']
        train_result = _pass(model, _loader(train_ds, cfg, True, epoch, rank, world), device, optimizer, scaler,
                             cfg.amp, cfg.threshold, cfg.grad_clip, cfg.input_color_space, cfg=cfg,
                             progress_desc=f'{variant} train {epoch+1}/{cfg.epochs}')
        train_result = _reduce_result(train_result, device)
        val_result, val_metrics = _pass(base_model, _loader(val_ds, cfg, rank=rank, world=world),
                                        device, threshold=cfg.threshold,
                                        input_color_space=cfg.input_color_space, cfg=cfg, return_metrics=True,
                                        progress_desc=f'{variant} val {epoch+1}/{cfg.epochs}')
        val_result = _reduce_result(val_result, device, val_metrics)
        if not train_result['eligible_samples'] or not val_result['count']:
            raise ValueError('Train and validation must each contain pixels eligible for supervision')
        scheduler.step()
        order = [train_ds.rows[i]['sample'] for i in epoch_indices(len(train_ds), cfg.seed, epoch)]
        row = {'epoch': epoch, 'lr': used_lr, 'global_batch_size': cfg.batch_size,
               'per_rank_batch_size': cfg.batch_size // world, 'sample_order_sha256': canonical_hash(order),
               'train': train_result, 'val': val_result, 'seconds': time.perf_counter()-t0}
        rng = {'torch':torch.get_rng_state(), 'numpy':np.random.get_state(), 'python':random.getstate(),
               'cuda':torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}
        rng_by_rank = [None for _ in range(world)]
        if world > 1: torch.distributed.all_gather_object(rng_by_rank, rng)
        else: rng_by_rank = [rng]
        ck = {'epoch': epoch, 'model': base_model.state_dict(), 'optimizer': optimizer.state_dict(),
              'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'best_iou': best,
              'protocol_hash': phash, 'variant': variant, 'config': cfg.normalized(), 'rng_by_rank':rng_by_rank,
              'ddp_world_size':world, 'global_batch_size':cfg.batch_size, 'execution':p.get('execution'),
              'architecture_revision':architecture_revision(cfg.candidate_slots, cfg.color_relations, cfg.downsample_stages, cfg.group_regions, cfg.group_slots,
                                                            cfg.uv_difference_fusion)}
        score = val_result['iou'] if val_result['iou'] is not None else -float('inf')
        if score > best:
            best = score; ck['best_iou'] = best
            distributed.primary_call(lambda: _save_checkpoint(ck, out/'best.pt'))
        distributed.primary_call(lambda: _save_checkpoint(ck, out/'latest.pt'))
        def append_history():
            with history_path.open('a') as f: f.write(json.dumps(row)+'\n')
        distributed.primary_call(append_history)
        if rank == 0:
            uv_status = ''
            if cfg.uv_relation_loss_weight > 0 and not cfg.uv_difference_fusion:
                uv_status = (f" uv_pos={val_result['uv_positive_mean']}"
                             f" uv_neg={val_result['uv_negative_mean']}"
                             f" uv_false_pass={val_result['uv_negative_pass_rate']}")
            print(f"{variant} epoch {epoch+1}/{cfg.epochs} global_batch={cfg.batch_size} "
                  f"train_loss={train_result['loss']:.4f} val_iou={val_result['iou']} "
                  f"val_area_mae_pp={val_result['area_mae_pp']}{uv_status}", flush=True)
        if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch: break
    return out


def load_checkpoint(path, device=None):
    device = pick_device(device)
    # Checkpoints are saved from DDP CUDA runs. Load their storages on CPU first
    # so a transient CUDA initialization/allocator issue cannot break deserialization.
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = Config(**ck['config'])
    if ck.get('architecture_revision') != architecture_revision(
            cfg.candidate_slots, cfg.color_relations, cfg.downsample_stages,
            cfg.group_regions, cfg.group_slots, cfg.uv_difference_fusion):
        raise ValueError('Checkpoint revision differs from its configured v3 architecture')
    variant = ck['variant']
    model = build_model(variant, cfg).to(device); model.load_state_dict(ck['model']); model.eval()
    return model, cfg, ck, device


def evaluate_checkpoint(checkpoint, device=None, benchmark_repeats=20):
    model, cfg, ck, device = load_checkpoint(checkpoint, device)
    current = protocol(cfg, ck['variant'], execution=ck.get('execution'))
    if canonical_hash({k:v for k,v in current.items() if k != 'variant'}) != ck['protocol_hash']:
        raise ValueError('Evaluation dataset/config fingerprint differs from the training run')
    ds = PairDataset(cfg.split_csv, 'test', cfg.seed, augment=False,
                     image_column=cfg.image_column)
    metrics = Metrics(); model.eval()
    with torch.inference_mode():
        for batch in _loader(ds, cfg):
            rgb = batch['rgb'].to(device); target = batch['target'].to(device); valid = valid_pixels(rgb, cfg.input_color_space)
            outputs = model(rgb)
            logits = outputs['max_logits'] if isinstance(outputs, dict) else outputs
            metrics.update(logits, target, valid, cfg.threshold)
        sample = ds[0]['rgb'][None].to(device)
        for _ in range(5): model(sample)
        if device.type == 'cuda': torch.cuda.synchronize(device)
        times=[]
        for _ in range(max(1,benchmark_repeats)):
            t=time.perf_counter(); model(sample)
            if device.type == 'cuda': torch.cuda.synchronize(device)
            times.append((time.perf_counter()-t)*1000)
    result = metrics.compute()
    result.update({'variant': ck['variant'], 'checkpoint': str(checkpoint),
                   'latency_ms_mean': float(np.mean(times)), 'latency_ms_p95': float(np.percentile(times,95)),
                   'latency_scope': 'batch1 fp32 device tensor to logits, all preprocessing used by this variant included; excludes disk IO and host/device transfer',
                   'input_hw': list(sample.shape[-2:]), 'benchmark_repeats': len(times),
                   'protocol_hash': ck['protocol_hash'], 'precision': 'fp32',
                   'parameters': sum(p.numel() for p in model.parameters()), 'device': str(device)})
    out=Path(checkpoint).parent/'test_metrics.json'; out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result, indent=2)); return result


def predict_image(checkpoint, image_path, output_dir, device=None):
    model,cfg,ck,device=load_checkpoint(checkpoint,device)
    with Image.open(image_path) as im: rgb=np.asarray(im.convert('RGB'),dtype=np.uint8).copy()
    x=torch.from_numpy(rgb).permute(2,0,1).float()[None].to(device)/255
    valid=valid_pixels(x,cfg.input_color_space)
    if device.type=='cuda': torch.cuda.synchronize(device)
    t=time.perf_counter()
    with torch.inference_mode():
        outputs = model(x)
        if isinstance(outputs, dict) and 'relation_logits' in outputs:
            prob = outputs['max_logits'].sigmoid()
            pure_probability = None
            candidate_areas = None
        elif isinstance(outputs, dict):
            prob = outputs['max_probability']
            pure_probability = outputs['pure_probability']
            candidate_areas = outputs['candidate_areas'][0].cpu().tolist()
        else:
            prob = outputs.sigmoid()
            pure_probability = None
            candidate_areas = None
    if device.type=='cuda': torch.cuda.synchronize(device)
    latency_ms=(time.perf_counter()-t)*1000
    pred=((prob>=cfg.threshold) & valid)[0,0].cpu().numpy().astype(np.uint8)*255
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    Image.fromarray(pred).save(out/'mask.png')
    if pure_probability is not None:
        pure = ((pure_probability >= cfg.threshold) & valid)[0, 0].cpu().numpy().astype(np.uint8)*255
        Image.fromarray(pure).save(out/'pure_candidates.png')
    Image.fromarray(valid[0,0].cpu().numpy().astype(np.uint8)*255).save(out/'valid.png')
    result={'checkpoint':str(checkpoint),'image':str(image_path),'threshold':cfg.threshold,
            'area_valid_fraction':float(pred.sum()/255/valid.sum().item()) if valid.any() else None,
            'single_call_latency_ms':latency_ms,'device':str(device)}
    if candidate_areas is not None:
        result['candidate_areas_valid_pixels'] = candidate_areas
        result['candidate_areas_valid_fraction'] = [
            float(area / max(1, valid.sum().item())) for area in candidate_areas]
    (out/'prediction.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
