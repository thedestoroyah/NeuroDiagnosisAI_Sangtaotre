"""Chạy đủ 424 ca MRI, xuất số chính trên 152 ca không cờ và số toàn bộ để đối chiếu."""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch

from build_dataset import write_json
from evaluation_core import load_models, run_mri, summarize_mri, expert_summary, provenance
from mri_plan_reporting import export_mri_plan
from primary_first import primary_ids

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--dataset',type=Path,required=True)
parser.add_argument('--audit',type=Path,required=True)
parser.add_argument('--repo',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--device',default='cpu')
parser.add_argument('--primary-first',action='store_true',help='chạy 152 ca không cờ trước, 272 ca còn lại sau')
args=parser.parse_args()
torch.set_num_threads(4)
torch.set_num_interop_threads(2)
args.output.mkdir(parents=True,exist_ok=True)
started=time.time()
print('START',datetime.now().isoformat(),'device',args.device,flush=True)
settings={'yolo_conf':.25,'roi_iou_ok':.5,'train_crop_margin':.15,'run_xai':True,'device':args.device}
weights=args.repo/'backend/ai_core/weights'
audit=json.loads(args.audit.read_text(encoding='utf-8'))
meta=provenance(args.repo,weights,args.dataset)
write_json(args.output/'input_provenance.json',meta)
write_json(args.output/'run_protocol.json',dict(settings,n_total=424,n_primary=152,started_at=datetime.now().isoformat()))
print('Loading MRI models',flush=True)
models=load_models(args.repo,weights,args.device)
print('MODELS_LOADED',round(time.time()-started,1),flush=True)
first_ids=primary_ids(audit,[c['case_id'] for c in json.loads((args.dataset/'manifest.json').read_text(encoding='utf-8'))]) if args.primary_first else None
rows=run_mri(args.dataset,models,args.output,limit=None,run_xai=True,first_ids=first_ids)
legacy=json.loads((Path(__file__).parent/'references/legacy_report/legacy_metrics_reference.json').read_text(encoding='utf-8'))
result=export_mri_plan(args.output,rows,audit,summarize_mri(rows),expert_summary(None,rows),meta,legacy,settings)
write_json(args.output/'execution_time.json',{'started_epoch':started,'elapsed_seconds':time.time()-started,'finished_at':datetime.now().isoformat()})
print('FINISHED',datetime.now().isoformat(),json.dumps(result['completion']),flush=True)
