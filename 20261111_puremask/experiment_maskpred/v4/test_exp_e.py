import json
import os
from pathlib import Path
import subprocess

import pytest
import torch

from maskpred.config import Config, load_config
from maskpred.engine import _pass, build_model, load_checkpoint
from maskpred.models import architecture_revision

BASE = Path(__file__).resolve().parent


def test_e_only_changes_d_depth():
    d = load_config(BASE / 'config_exp_d.json')
    e = load_config(BASE / 'config_exp_e.json')
    assert d.downsample_stages == 3
    assert e.downsample_stages == 2
    actual = e.normalized()
    assert actual.pop('downsample_stages') == 2
    assert actual == d.normalized()


def test_e_bottleneck_and_training_gradients():
    torch.set_num_threads(1)
    cfg = Config(split_csv='unused.csv', width=4, downsample_stages=2,
                 color_relations=True, relation_anchors=8, relation_loss_weight=1.)
    model = build_model('rgb', cfg)
    sizes = []
    handle = model.rgb_encoder.register_forward_hook(
        lambda module, args, output: sizes.append([tuple(x.shape[-2:]) for x in output]))
    batch = {'rgb': torch.rand(1, 3, 48, 64) * .7 + .1,
             'target': torch.zeros(1, 1, 48, 64)}
    batch['target'][:, :, 6:38, 10:48] = 1
    result = _pass(model, [batch], torch.device('cpu'),
                   optimizer=torch.optim.AdamW(model.parameters()), cfg=cfg)
    handle.remove()
    assert sizes == [[(48, 64), (24, 32), (12, 16)]]
    assert len(model.decoder) == 2
    assert result['loss'] == pytest.approx((result['mask_loss'] + result['relation_loss']) / 2)
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    assert model.relations.uv_compare[0].weight.grad.abs().sum() > 0
    assert model.relations.selector[0].weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        output = model(batch['rgb'])
    assert output['max_logits'].shape == (1, 1, 48, 64)


def test_e_checkpoint_roundtrip_and_revision(tmp_path):
    torch.set_num_threads(1)
    cfg = Config(split_csv='unused.csv', width=4, downsample_stages=2,
                 color_relations=True, relation_anchors=8)
    model = build_model('rgb', cfg).eval()
    rev = architecture_revision(cfg.candidate_slots, cfg.color_relations, cfg.downsample_stages)
    assert rev != architecture_revision(0, True)
    path = tmp_path / 'best.pt'
    torch.save({'config': cfg.normalized(), 'model': model.state_dict(),
                'variant': 'rgb', 'epoch': 0, 'architecture_revision': rev}, path)
    restored, loaded_cfg, _, _ = load_checkpoint(path, 'cpu')
    x = torch.rand(1, 3, 48, 64)
    with torch.no_grad():
        assert torch.equal(model(x)['max_logits'], restored(x)['max_logits'])
    assert loaded_cfg.downsample_stages == 2


def test_existing_d_checkpoint_and_protocol_remain_compatible():
    torch.set_num_threads(1)
    path = BASE / 'runs/exp-d/norm_srgb_gated_candidates_mean/rgb/best.pt'
    model, cfg, ck, _ = load_checkpoint(path, 'cpu')
    assert cfg.downsample_stages == 3
    assert 'downsample_stages' not in cfg.normalized()
    assert cfg.normalized() == ck['config']
    assert len(model.rgb_encoder.blocks) == 4
    assert len(model.decoder) == 3
    assert architecture_revision(0, True) == ck['architecture_revision']


def test_invalid_downsampling_depth_rejected(tmp_path):
    for depth in (0, 1, 4, 2.5, True):
        path = tmp_path / 'bad.json'
        path.write_text(json.dumps({'split_csv': 'unused.csv', 'downsample_stages': depth}))
        with pytest.raises(ValueError, match='downsample_stages'):
            load_config(path)


def test_e_launch_uses_norm_srgb_and_two_gpus(tmp_path):
    recorder = tmp_path / 'record_python'
    log = tmp_path / 'calls.txt'
    recorder.write_text('#!/bin/bash\nprintf "%s|%s\\n" "$CUDA_VISIBLE_DEVICES" "$*" >> "$CALL_LOG"\n')
    recorder.chmod(0o755)
    result = subprocess.run(['bash', str(BASE / 'launch_ddp.sh'), 'exp-e'],
                            env={**os.environ, 'TRAIN_PYTHON': str(recorder), 'CALL_LOG': str(log)},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    calls = log.read_text().splitlines()
    assert len(calls) == 2
    assert calls[0] == '0,1|prepare_manifests.py --variant norm_srgb --defer-file-checks'
    assert '--nproc_per_node=2' in calls[1] and '--experiment exp-e' in calls[1]
    assert calls[1].startswith('0,1|')
