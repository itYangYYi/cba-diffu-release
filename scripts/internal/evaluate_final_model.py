#!/usr/bin/env python3
"""Deterministic one-model evaluation on the frozen 5000-sample test set."""
from __future__ import annotations
import argparse, csv, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import ndimage
from skimage.metrics import structural_similarity

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from utils.dataloader import OccamInversionDataset
from scripts.internal.ablation_iou import load_model, run_inference, compute_multi_threshold_iou, compute_directional_iou, compute_boundary_iou

METRICS=("RMSE","MAE","SSIM","mIoU","IoU@0.5","IoU_high","IoU_low","Boundary_IoU","Inference_ms")

def digest_file(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def seed_for(base:int,key:str)->int:
    return int.from_bytes(hashlib.sha256(f"{base}\0{key}".encode()).digest()[:8],'big')%(2**31-1)

def set_seed(seed:int):
    random.seed(seed); np.random.seed(seed%(2**32)); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--name',required=True); p.add_argument('--type',required=True)
    p.add_argument('--weights',type=Path,required=True); p.add_argument('--test-data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--timesteps',type=int)
    p.add_argument('--inference-seed',type=int,default=42); p.add_argument('--max-samples',type=int)
    a=p.parse_args(); ds=OccamInversionDataset(root_dir=str(a.test_data),is_log=True)
    names=[str(x['sample_name']) for x in ds.samples]
    if a.max_samples: names=names[:a.max_samples]
    if not names: raise RuntimeError('empty test set')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda': raise RuntimeError('final evaluation requires CUDA')
    model,is_diffusion=load_model(a.type,a.weights,device); rows=[]; preds=[]; targets_saved=[]
    thresholds=[0.3,0.5,0.75,1.0,1.5]; start_all=time.perf_counter()
    with torch.no_grad():
      for i,key in enumerate(names):
        x,y=ds[i]; set_seed(seed_for(a.inference_seed,key)); x=x.unsqueeze(0)
        torch.cuda.synchronize(); t=time.perf_counter(); out=run_inference(model,is_diffusion,x,device,timesteps=a.timesteps); torch.cuda.synchronize()
        ms=(time.perf_counter()-t)*1000; pred=out[0,0].cpu().numpy(); target=y.squeeze().numpy()
        vals=compute_multi_threshold_iou(target,pred,thresholds); high,low=compute_directional_iou(target,pred,.5)
        dr=float(target.max()-target.min()); row={'Model':a.name,'Sample':key,'RMSE':float(np.sqrt(np.mean((target-pred)**2))),
          'MAE':float(np.mean(np.abs(target-pred))),'SSIM':float(structural_similarity(target,pred,data_range=dr)) if dr>1e-8 else 1.0,
          'mIoU':float(np.mean(vals)),'IoU@0.5':float(vals[1]),'IoU_high':high,'IoU_low':low,
          'Boundary_IoU':compute_boundary_iou(target,pred,.5),'Inference_ms':ms}
        if not all(np.isfinite(float(row[m])) for m in METRICS): raise RuntimeError(f'nonfinite metrics {key}')
        rows.append(row); preds.append(pred.astype('<f4')); targets_saved.append(target.astype('<f4'))
        if (i+1)%100==0: print(f'PROGRESS {i+1}/{len(names)}',flush=True)
    a.output.mkdir(parents=True,exist_ok=False)
    with (a.output/'per_sample.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary={'Model':a.name,'Parameters':sum(x.numel() for x in model.parameters()),'Samples':len(rows)}
    for m in METRICS:
        v=np.asarray([r[m] for r in rows]); summary[m+'_mean']=float(v.mean()); summary[m+'_std']=float(v.std())
    with (a.output/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary)); w.writeheader(); w.writerow(summary)
    np.savez_compressed(a.output/'predictions.npz',sample=np.asarray(names),prediction=np.stack(preds),target=np.stack(targets_saved))
    manifest={'status':'VERIFIED','model':a.name,'model_type':a.type,'weights':str(a.weights),'weights_sha256':digest_file(a.weights),
      'test_root':str(a.test_data),'sample_count':len(rows),'sample_manifest_sha256':hashlib.sha256(('\n'.join(names)+'\n').encode()).hexdigest(),
      'inference_seed':a.inference_seed,'per_sample_seed_rule':'sha256(inference_seed\\0sample_name)','timesteps':a.timesteps,
      'device':str(device),'elapsed_seconds':time.perf_counter()-start_all}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2),flush=True)
if __name__=='__main__': main()
