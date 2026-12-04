import torch
from maskpred.config import load_config
from maskpred.engine import build_model, _pass
from maskpred.relations import ColorRelations, relation_loss


def test_gating_selection_and_invalid_pixels():
    torch.set_num_threads(1)
    module = ColorRelations(8, anchors=8)
    feature = torch.randn(1, 8, 6, 8)
    rgb = torch.rand(1, 3, 6, 8)
    valid = torch.ones(1, 1, 6, 8, dtype=torch.bool)
    valid[:, :, :2] = False
    changed = rgb.clone(); changed[:, :, :2] = .99
    a = module(feature, rgb, valid, 'srgb')
    b = module(feature, changed, valid, 'srgb')
    assert torch.allclose(a['max_logits'], b['max_logits'])
    expected = a['rgb_relation_logits'].sigmoid()*a['uv_relation_logits'].sigmoid()
    assert torch.allclose(a['relation_logits'].sigmoid(), expected, atol=1e-6)
    assert not a['candidate_masks'].masked_select(~valid.expand_as(a['candidate_masks'])).any()
    assert a['selection_weights'].sum() == 1
    assert ((a['selection_weights']==0)|(a['selection_weights']==1)).all()
    k=a['selection_weights'].argmax(1).item()
    assert torch.allclose(a['max_probability'],a['candidate_masks'][:,k:k+1])
    empty = torch.zeros_like(valid)
    out = module(feature, rgb, empty, 'srgb')
    assert torch.isfinite(out['max_logits']).all() and not out['max_probability'].any()
    assert relation_loss(out['relation_logits'],out['relation_indices'],empty.float(),empty)==0


def test_mass_threshold_drops_small_candidates_and_keeps_fallback():
    torch.set_num_threads(1)
    module = ColorRelations(4, anchors=8, mass_fraction_threshold=.99)
    feature = torch.randn(1, 4, 6, 8, requires_grad=True)
    rgb = torch.rand(1, 3, 6, 8) * .8 + .1
    valid = torch.ones(1, 1, 6, 8, dtype=torch.bool)
    out = module(feature, rgb, valid, 'srgb')
    kept = out['candidate_masks'].flatten(2).sum(-1).squeeze(0) > 0
    assert kept.sum() == 1
    assert torch.isfinite(out['max_logits']).all()
    out['max_probability'].mean().backward()
    assert feature.grad is not None and torch.isfinite(feature.grad).all()


def test_loss_ignores_background_and_self():
    idx=torch.tensor([0,1,2]);target=torch.tensor([[[[1.,0.,0.]]]])
    scores=torch.zeros(1,3,3,requires_grad=True)
    relation_loss(scores,idx,target,torch.ones_like(target,dtype=torch.bool)).backward()
    assert scores.grad[0,1,2]==0 and scores.grad[0,0,0]==0
    assert scores.grad[0,0,1]>0


def test_training_gradients_and_a_unchanged():
    torch.set_num_threads(1)
    a=load_config('config_exp_a.json');b=load_config('config_exp_b.json')
    assert 'color_relations' not in a.normalized()
    for key,value in a.normalized().items(): assert b.normalized()[key]==value
    model=build_model('rgb',b)
    batch={'rgb':torch.rand(1,3,48,64)*.7+.1,'target':torch.zeros(1,1,48,64)}
    batch['target'][:,:,8:35,10:45]=1
    result=_pass(model,[batch],torch.device('cpu'),optimizer=torch.optim.AdamW(model.parameters()),cfg=b,input_color_space='srgb')
    assert result['loss']>0
    assert abs(result['loss']-(result['mask_loss']+result['relation_loss'])/2)<1e-6
    assert b.relation_loss_weight==1.
    for name,p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    assert model.relations.selector[0].weight.grad.abs().sum()>0
    assert model.relations.uv_compare[0].weight.grad.abs().sum()>0
    model.eval()
    with torch.no_grad(): out=model(batch['rgb'])
    assert out['max_logits'].shape==(1,1,48,64)
