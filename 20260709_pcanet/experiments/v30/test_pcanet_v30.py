from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT=Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:sys.path.insert(0,str(PROJECT_ROOT))
from experiments.v30.train_pcanet_v30 import Config, build_model, compose_gate, load_weights  # noqa: E402
from experiments.v6.train_pcanet_v6 import angular_errors_radians, build_device, seed_everything, summarize_angular_errors_deg  # noqa: E402
from split_data import collect_sample_paths_from_ids, read_sample_ids_from_txt  # noqa: E402
from twobranch_cc.dataset import PureColorMSIColorConstancyDataset  # noqa: E402

def parser():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--task-name',required=True);p.add_argument('--fusion-mode',choices=('proposal','risk_only','safe_only','risk_safe'),required=True);p.add_argument('--safe-feature-mode',choices=('base','action'),default='base');p.add_argument('--device',default='cuda:0');p.add_argument('--gpu-ids',default='0');p.add_argument('--batch-size',type=int,default=16);p.add_argument('--num-workers',type=int,default=0);p.add_argument('--seed',type=int,default=42);p.add_argument('--split-txt',default=str(PROJECT_ROOT/'Dataset'/'testv2.txt'));p.add_argument('--rgb-dir',default='/mnt/d/nuoqi/Pure-Color/20260624_msiawb/rgb_input_resize16');p.add_argument('--ms-dir',default='/mnt/d/nuoqi/Pure-Color/20260624_msiawb/msi_input');p.add_argument('--wp-dir',default='/mnt/d/nuoqi/Pure-Color/20260624_msiawb/rgb_wp');p.add_argument('--official-epcc-checkpoint',default='/mnt/d/nuoqi/Pure-Color/20260709_methods/epcc-master/epcc-master/checkpoints/epcc#renorm#rgb_input_resize16&training#val/best.ckpt');p.add_argument('--output-root',default=str(PROJECT_ROOT/'awb-output'));p.add_argument('--experiment-dir',default='v30-reliable-fusion');p.add_argument('--prediction-label',default='v30_final');return p

def main():
 a=parser().parse_args();seed_everything(a.seed);device=build_device(a.device);c=Config(official_epcc_checkpoint=a.official_epcc_checkpoint,device=a.device,gpu_ids=tuple(int(x) for x in a.gpu_ids.split(',') if x.strip()),safe_feature_mode=a.safe_feature_mode);model=build_model(c,device);load_weights(model,a.checkpoint,device,a.safe_feature_mode=='action');model.eval();ids=read_sample_ids_from_txt(a.split_txt);samples=collect_sample_paths_from_ids(ids,a.rgb_dir,a.ms_dir,a.wp_dir);loader=DataLoader(PureColorMSIColorConstancyDataset(samples,c.patch_size,False,preserve_rgb_resolution=True),batch_size=a.batch_size,shuffle=False,num_workers=a.num_workers);rows=[]
 with torch.no_grad():
  for b in loader:
   rgb,ms,gt=(b[k].to(device) for k in ('rgb','ms','white_point'));o=model(rgb,ms);gate=torch.ones_like(o['risk']) if a.fusion_mode=='proposal' else compose_gate(o['risk_logit'],o['safe_logit'],a.fusion_mode);final=F.normalize(o['white_point_base']+gate*o['delta_wp'],p=2,dim=1);base=torch.rad2deg(angular_errors_radians(o['white_point_base'],gt)).cpu();candidate=torch.rad2deg(angular_errors_radians(o['candidate_white_point'],gt)).cpu();error=torch.rad2deg(angular_errors_radians(final,gt)).cpu()
   for i,sid in enumerate(b['sample_id']):rows.append({'sample_id':sid,'epcc_base_error_deg':float(base[i]),'candidate_error_deg':float(candidate[i]),'final_error_deg':float(error[i]),'risk':float(o['risk'][i]),'safe':float(o['safe'][i]),'gate':float(gate[i]),'final_minus_base_deg':float(error[i]-base[i])})
 rows.sort(key=lambda x:x['final_error_deg']);stats=lambda key:summarize_angular_errors_deg([x[key]*torch.pi/180 for x in rows]);count=max(1,len(rows)//4);epcc_worst=sorted(rows,key=lambda x:x['epcc_base_error_deg'],reverse=True)[:count];summary={'task_name':a.task_name,'fusion_mode':a.fusion_mode,'num_samples':len(rows),'angular_stats_deg':{'epcc_base':stats('epcc_base_error_deg'),'candidate':stats('candidate_error_deg'),a.prediction_label:stats('final_error_deg')},'safety_metrics':{'better':sum(x['final_minus_base_deg']<0 for x in rows),'worse':sum(x['final_minus_base_deg']>0 for x in rows),'mean_final_minus_base_deg':sum(x['final_minus_base_deg'] for x in rows)/len(rows),'max_final_minus_base_deg':max(x['final_minus_base_deg'] for x in rows)},'epcc_worst25':{'base_mean':sum(x['epcc_base_error_deg'] for x in epcc_worst)/len(epcc_worst),'final_mean':sum(x['final_error_deg'] for x in epcc_worst)/len(epcc_worst),'better':sum(x['final_error_deg']<x['epcc_base_error_deg'] for x in epcc_worst)},'gate_stats':{k:sum(x[k] for x in rows)/len(rows) for k in ('risk','safe','gate')}};out=Path(a.output_root)/a.experiment_dir/a.task_name/Path(a.split_txt).stem/Path(a.checkpoint).stem;out.mkdir(parents=True,exist_ok=True);(out/'sample_predictions.json').write_text(json.dumps(rows,indent=2));(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print(f'Saved test artifacts to: {out}')
if __name__=='__main__':main()
