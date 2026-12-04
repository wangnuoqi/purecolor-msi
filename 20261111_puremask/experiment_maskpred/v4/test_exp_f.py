import json
import os
from pathlib import Path
import subprocess

import pytest
import torch

from maskpred.config import Config, load_config
from maskpred import relations
from maskpred.engine import _pass, _reduce_result, build_model, load_checkpoint, protocol, canonical_hash

BASE = Path(__file__).resolve().parent


def test_f_matches_d_except_uv_weight_and_same_architecture():
    torch.set_num_threads(1)
    d = load_config(BASE / 'config_exp_d.json')
    f = load_config(BASE / 'config_exp_f.json')
    values = f.normalized()
    assert values.pop('uv_relation_loss_weight') == 2.
    assert values == d.normalized()
    dm, fm = build_model('rgb', d), build_model('rgb', f)
    assert len(fm.rgb_encoder.blocks) == 4
    assert list(dm.state_dict()) == list(fm.state_dict())
    assert all(a.shape == b.shape for a, b in zip(dm.state_dict().values(), fm.state_dict().values()))


def test_f_weighted_training_loss_and_gradients():
    torch.set_num_threads(1)
    cfg = Config(split_csv='unused.csv', width=4, color_relations=True,
                 relation_anchors=8, relation_loss_weight=1., uv_relation_loss_weight=2.)
    model = build_model('rgb', cfg)
    target = torch.zeros(1, 1, 48, 64)
    target[:, :, 8:35, 10:45] = 1
    result = _pass(model, [{'rgb': torch.rand(1, 3, 48, 64)*.7+.1, 'target': target}],
                   torch.device('cpu'), optimizer=torch.optim.AdamW(model.parameters()), cfg=cfg)
    expected = (result['mask_loss'] + result['relation_loss'] + 2*result['uv_relation_loss'])/4
    assert result['loss'] == pytest.approx(expected)
    assert result['uv_negative_pair_count'] > 0
    assert 0 <= result['uv_negative_pass_rate'] <= 1
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert model.relations.uv_compare[0].weight.grad.abs().sum() > 0
    assert model.relations.selector[0].weight.grad.abs().sum() > 0


def test_direct_uv_loss_corrects_saturated_negative_pairs():
    # Direct BCE receives raw UV logits; sigmoid saturation cannot hide a wrong pair.
    scores = torch.full((1, 3, 3), 12., requires_grad=True)
    target = torch.tensor([[[[1., 0., 0.]]]])
    valid = torch.ones_like(target, dtype=torch.bool)
    relations.relation_loss(scores, torch.arange(3), target, valid).backward()
    assert scores.grad[0, 0, 1] > .2
    assert scores.grad[0, 1, 2] == 0  # background/background
    assert scores.grad[0, 0, 0] == 0  # self


def test_uv_loss_updates_only_uv_branch_when_used_alone():
    torch.set_num_threads(1)
    cfg = Config(split_csv='unused.csv', width=4, color_relations=True, relation_anchors=8,
                 uv_relation_loss_weight=2.)
    model = build_model('rgb', cfg)
    x = torch.rand(1, 3, 48, 64)*.7+.1
    target = torch.zeros(1, 1, 48, 64); target[:, :, 8:35, 10:45] = 1
    from maskpred.features import valid_pixels
    out = model(x)
    relations.relation_loss(out['uv_relation_logits'], out['relation_indices'], target, valid_pixels(x)).backward()
    for name, p in model.named_parameters():
        if 'relations.uv_compare.' in name:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
        else:
            assert p.grad is None, name


def test_relation_statistics_ignore_self_invalid_and_unknown_pairs():
    logits = torch.tensor([[[5., -5., 5.], [5., 5., -5.], [5., -5., 5.]]])
    target = torch.tensor([[[[1., 1., 0.]]]])
    valid = torch.ones_like(target, dtype=torch.bool)
    stats = relations.relation_statistics(logits, torch.arange(3), target, valid)
    assert stats['positive_pair_count'] == 2
    assert stats['negative_pair_count'] == 4
    assert stats['positive_probability_sum'] == pytest.approx(1.)
    assert stats['negative_probability_sum'] == pytest.approx(2.)
    assert stats['positive_reject_count'] == 1
    assert stats['negative_pass_count'] == 2
    empty = relations.relation_statistics(logits, torch.arange(3), target, torch.zeros_like(valid))
    assert all(value == 0 for value in empty.values())
    background = relations.relation_statistics(logits, torch.arange(3), torch.zeros_like(target), valid)
    assert all(value == 0 for value in background.values())


def test_f_empty_pass_does_not_report_fake_perfect_uv_scores():
    torch.set_num_threads(1)
    cfg=Config(split_csv='unused.csv',width=4,color_relations=True,relation_anchors=8,
               uv_relation_loss_weight=2.)
    result=_pass(build_model('rgb',cfg),
                 [{'rgb':torch.ones(1,3,16,16),'target':torch.zeros(1,1,16,16)}],
                 torch.device('cpu'),cfg=cfg)
    assert result['eligible_samples']==0
    assert result['uv_positive_pair_count']==result['uv_negative_pair_count']==0
    for name in ('uv_positive_mean','uv_negative_mean','uv_positive_reject_rate','uv_negative_pass_rate'):
        assert result[name] is None


def test_uv_metrics_reduce_counts_before_computing_rates(monkeypatch):
    from maskpred import engine
    # Rank 0 and rank 1 have unequal sample and positive/negative pair counts.
    result = {'mask_loss':1., 'relation_loss':2., 'uv_relation_loss':3.,
              'loss':2.25, 'eligible_samples':2, 'invalid_samples':0,
              'uv_positive_pair_count':2, 'uv_negative_pair_count':4,
              'uv_positive_probability_sum':1., 'uv_negative_probability_sum':2.,
              'uv_positive_reject_count':1, 'uv_negative_pass_count':2}
    peer = [torch.tensor([3.,1.]), torch.tensor([4.,1.]), torch.tensor([5.,1.]),
            torch.tensor([8.,2.,7.,.2,0.,0.]), torch.tensor([4.25,1.,0.])]
    monkeypatch.setattr(engine.torch.distributed, 'is_initialized', lambda: True)
    def reduce(tensor):
        tensor.add_(peer.pop(0).to(dtype=tensor.dtype))
    monkeypatch.setattr(engine.torch.distributed, 'all_reduce', reduce)
    out = _reduce_result(result, torch.device('cpu'))
    assert not peer
    assert out['uv_positive_mean'] == pytest.approx(.8)
    assert out['uv_negative_mean'] == pytest.approx(2.2/6)
    assert out['uv_positive_reject_rate'] == pytest.approx(.1)
    assert out['uv_negative_pass_rate'] == pytest.approx(2/6)
    assert out['uv_relation_loss'] == pytest.approx(11/3)
    assert out['loss'] == pytest.approx(8.75/3)


@pytest.mark.parametrize('weight,color', [(-1,True),(float('nan'),True),(float('inf'),True),(2,False)])
def test_bad_uv_supervision_config_rejected(tmp_path, weight, color):
    p = tmp_path / 'bad.json'
    p.write_text(json.dumps({'split_csv':'unused.csv', 'uv_relation_loss_weight':weight,
                             'color_relations':color}))
    with pytest.raises(ValueError, match='uv_relation_loss_weight'):
        load_config(p)


def test_f_checkpoint_roundtrip_and_distinct_loss_protocol(tmp_path):
    torch.set_num_threads(1)
    cfg = Config(split_csv='unused.csv', width=4, color_relations=True,
                 relation_anchors=8, uv_relation_loss_weight=2.)
    model = build_model('rgb', cfg)
    from maskpred.models import architecture_revision
    rev = architecture_revision(0, True)
    path = tmp_path / 'best.pt'
    torch.save({'model':model.state_dict(), 'config':cfg.normalized(), 'variant':'rgb',
                'epoch':0, 'architecture_revision':rev}, path)
    loaded, actual, _, _ = load_checkpoint(path, 'cpu')
    assert actual.uv_relation_loss_weight == 2.
    assert list(loaded.state_dict()) == list(model.state_dict())
    audit = {'split_sha256':'x','file_stats_sha256':'y','manifest_sha256':None}
    audits = {'train':audit,'additional_train':None,'validation':None}
    f = protocol(cfg,'rgb',audits=audits)
    cfg.uv_relation_loss_weight = 0.
    d = protocol(cfg,'rgb',audits=audits)
    assert f['loss'] != d['loss']
    assert canonical_hash(f) != canonical_hash(d)


def test_f_launch_routes_to_norm_srgb_and_physical_23(tmp_path):
    exe, log = tmp_path/'record', tmp_path/'calls.txt'
    exe.write_text('#!/bin/bash\nprintf "%s|%s\\n" "$CUDA_VISIBLE_DEVICES" "$*" >> "$CALL_LOG"\n')
    exe.chmod(0o755)
    result = subprocess.run(['bash',str(BASE/'launch_ddp.sh'),'exp-f'],
                            env={**os.environ,'TRAIN_PYTHON':str(exe),'CALL_LOG':str(log)},
                            capture_output=True,text=True)
    assert result.returncode == 0, result.stderr
    calls = log.read_text().splitlines()
    assert calls[0] == '2,3|prepare_manifests.py --variant norm_srgb --defer-file-checks'
    assert calls[1].startswith('2,3|') and '--experiment exp-f' in calls[1]


def test_previous_checkpoints_keep_protocol_hashes():
    torch.set_num_threads(1)
    runs={'a':'grayworld_gamma','b':'grayworld_gamma_gated_candidates_mean',
          'c':'norm_srgb','d':'norm_srgb_gated_candidates_mean',
          'e':'norm_srgb_gated_candidates_mean'}
    for exp, sub in runs.items():
        root=BASE/'runs'/('exp-'+exp)/sub/'rgb'
        if not (root/'best.pt').exists():
            continue
        _,cfg,ck,_=load_checkpoint(root/'best.pt','cpu')
        assert cfg.uv_relation_loss_weight == 0.
        audits=json.loads((root/'data_audit.json').read_text())
        audits.setdefault('additional_train',None)
        original=json.loads((root/'protocol.json').read_text())
        p=protocol(cfg,'rgb',execution=original.get('execution'),audits=audits)
        assert canonical_hash({k:v for k,v in p.items() if k!='variant'}) == ck['protocol_hash'], exp


def test_f_synthetic_cpu_epoch_checkpoint_and_resume(tmp_path):
    import csv
    import numpy as np
    from PIL import Image
    from maskpred.engine import train, collect_data_audits

    torch.set_num_threads(1)
    rows=[]
    rng=np.random.default_rng(9)
    for i in range(6):
        image, mask=f'image_{i}.png',f'mask_{i}.png'
        Image.fromarray(rng.integers(32,210,(16,16,3),dtype=np.uint8)).save(tmp_path/image)
        target=np.zeros((16,16),dtype=np.uint8);target[:,:8]=255
        Image.fromarray(target).save(tmp_path/mask)
        rows.append({'sample':str(i),'split':'train' if i<4 else 'val',
                     'image_norm_srgb':image,'mask':mask})
    path=tmp_path/'split.csv'
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    cfg=Config(split_csv=str(path),image_column='image_norm_srgb',width=4,
               hist_bins=2,hist_window=2,hist_stride=2,workers=0,epochs=2,batch_size=2,
               color_relations=True,relation_anchors=8,relation_loss_weight=1.,uv_relation_loss_weight=2.)
    audits=collect_data_audits(cfg)
    out=tmp_path/'run'
    train(cfg,'rgb',out,device='cpu',stop_after_epoch=1,audits=audits)
    _,restored,_,_=load_checkpoint(out/'best.pt','cpu')
    assert restored.uv_relation_loss_weight==2.
    train(cfg,'rgb',out,device='cpu',resume=True,audits=audits)
    history=[json.loads(s) for s in (out/'history.jsonl').read_text().splitlines()]
    assert [row['epoch'] for row in history]==[0,1]
    for row in history:
        for split in ('train','val'):
            values=row[split]
            assert values['uv_positive_pair_count']>0 and values['uv_negative_pair_count']>0
            assert values['loss']==pytest.approx((values['mask_loss']+values['relation_loss']+2*values['uv_relation_loss'])/4)
