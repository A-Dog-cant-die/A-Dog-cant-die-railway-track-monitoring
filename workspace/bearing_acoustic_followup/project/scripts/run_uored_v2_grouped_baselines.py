#!/usr/bin/env python3
"""UORED v2 paired source-only model selection; staged outer evaluation.

Train all folds first. This script does not open outer-bearing recordings for
scoring. Outputs are local research artifacts, not share bundles.
"""
from __future__ import annotations
import argparse, hashlib, json, os, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torchvision.models import resnet18

from run_uored_grouped_logstft_baseline import LABELS, NAME
from run_uored_matched_noise_frontend import load_noise_pools, mix
from run_uored_v2_preflight import spectrogram, sha256

SEEDS = (2026, 2027, 2028)
LRS = (0.0003, 0.001)
CS = (0.1, 1.0)
REPEATS = 3
EPOCHS = 50
CONDITIONS = ('clean', '-10', '-15')

def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    os.replace(tmp, path)

def model_new(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = resnet18(weights=None, num_classes=5)
    model.conv1 = torch.nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
    return model

def read_manifest(data):
    paths=sorted(data.rglob('*.csv'))
    assert len(paths)==60
    entries=json.loads((data.parent/'download_manifest.json').read_text(encoding='utf-8-sig'))['files']
    checks={e['filename']:e['sha256'] for e in entries}
    assert set(checks)=={p.name for p in paths}
    meta=[]
    for p in paths:
        m=NAME.fullmatch(p.name); assert m
        code,bid,stage=m.groups(); bid=int(bid)
        assert (code=='H' and stage=='0') or (code!='H' and stage in ('1','2'))
        meta.append({'path':p,'code':code,'bid':bid,'label':LABELS.index(code)})
    fault={c:sorted({r['bid'] for r in meta if r['code']==c}) for c in LABELS[1:]}
    assert all(len(v)==5 for v in fault.values()) and len(set().union(*map(set,fault.values())))==20
    return meta,checks,fault

def split(meta,fault,fold):
    test={fault[c][fold] for c in LABELS[1:]}; val={fault[c][(fold+1)%5] for c in LABELS[1:]}
    train={r['bid'] for r in meta}-test-val
    assert len(train)==12 and len(val)==len(test)==4 and not train&val and not train&test and not val&test
    parts=[[r for r in meta if r['bid'] in ids] for ids in (train,val,test)]
    assert [len(p) for p in parts]==[36,12,12]
    return parts

def waves(records,checks):
    result=[]
    for r in records:
        p=r['path']; assert sha256(p)==checks[p.name]
        x=pd.read_csv(p,usecols=['Acoustic'])['Acoustic'].to_numpy(dtype=np.float32)
        assert x.shape==(420000,) and np.isfinite(x).all()
        result.append(resample_poly(x,64,105).astype(np.float32).reshape(20,12800))
    return np.concatenate(result)

def assignments(pools,fold):
    # Shared by all models and all seeds. Separate source/noise pools by source ID and hash.
    rng=np.random.default_rng(20261206+10007*fold)
    train=rng.choice(len(pools['train']),20,replace=False)
    snr=rng.permutation(np.repeat([-10.,-15.],10))
    picks={k:[rng.choice(len(pools[k]),20,replace=False) for _ in range(REPEATS)] for k in ('validation','test')}
    return train,snr,picks

def noisy_views(w, noise_pool, picks):
    nrec=len(w)//20; result={'clean':[spectrogram(w)]}
    for snr in (-10,-15):
        result[str(snr)]=[]
        for pick in picks:
            x,measured=mix(w,np.tile(noise_pool[pick],(nrec,1)),snr)
            np.testing.assert_allclose(measured,snr,atol=1e-6)
            result[str(snr)].append(spectrogram(x))
    return result

def stats(a):
    return np.concatenate((a.mean(axis=2),a.std(axis=2)),axis=1).astype(np.float64)

def metric(y,p):
    cm=confusion_matrix(y,p,labels=np.arange(5))
    return {'macro_f1':float(f1_score(y,p,labels=np.arange(5),average='macro',zero_division=0)),
            'confusion_matrix':cm.tolist()}

def lr_probs(model,scaler,arr):
    return model.predict_proba(scaler.transform(stats(arr))).reshape(-1,20,5).mean(axis=1)

def cnn_probs(model,arr,mu,sd):
    model.eval(); preds=[]
    with torch.no_grad():
        for block in np.array_split(arr, max(1,(len(arr)+63)//64)):
            x=torch.from_numpy(((block-mu)/sd)[:,None,:,:].astype(np.float32))
            preds.append(torch.softmax(model(x),dim=1).numpy())
    return np.concatenate(preds).reshape(-1,20,5).mean(axis=1)

def evaluate_views(records,views,prob_fn):
    truth=np.array([r['label'] for r in records]); result={}; predictions={}
    for condition in CONDITIONS:
        preds=[prob_fn(x).argmax(axis=1) for x in views[condition]]
        result[condition]=[metric(truth,p) for p in preds]
        predictions[condition]=[p.tolist() for p in preds]
    avg=float(np.mean([np.mean([v['macro_f1'] for v in result[c]]) for c in CONDITIONS]))
    return avg,result,predictions

def do_train(args,meta,checks,fault):
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    script_hash=sha256(Path(__file__))
    protocol={'version':'v2-source-validation-20261206','script_sha256':script_hash,
      'preflight_sha256':sha256(Path(__file__).with_name('run_uored_v2_preflight.py')),
      'imported_noise_script_sha256':sha256(Path(__file__).with_name('run_uored_matched_noise_frontend.py')),
      'uored_manifest_sha256':sha256(args.uored_data.parent/'download_manifest.json'),
      'noise_manifest_sha256':sha256(args.noise_data/'noise_manifest.csv'),
      'labels':LABELS,'folds':5,'seeds':SEEDS,'learning_rates':LRS,'C':CS,'epochs':EPOCHS,
      'noise_repeats_validation':REPEATS,'batch_size':32,'threads':4,
      'selection':'mean record Macro-F1 across clean, -10, -15; best epoch per fit; LR chosen on seed 2026 then other seeds',
      'evaluation_is_development_only':True,'target_labels_used_for_training_or_selection':False}
    protocol_path=out/'protocol.json'
    if protocol_path.exists(): assert json.loads(protocol_path.read_text(encoding='utf-8'))==json.loads(json.dumps(protocol))
    else: atomic_json(protocol_path,protocol)
    torch.set_num_threads(4)
    for fold in range(1 if args.smoke else 5):
      fdir=out/f'fold_{fold}'; fdir.mkdir(exist_ok=True)
      if (fdir/'complete.json').exists():
        print(f'fold={fold} already complete',flush=True);continue
      train,val,_=split(meta,fault,fold)
      pools,noise_audit=load_noise_pools(args.noise_data,fold)
      pick,snr,picks=assignments(pools,fold)
      print(f'fold={fold} reading source and validation recordings',flush=True)
      train_wave=waves(train,checks); val_wave=waves(val,checks)
      noisy,measured=mix(train_wave,np.tile(pools['train'][pick],(len(train),1)),np.tile(snr,len(train)))
      np.testing.assert_allclose(measured,np.tile(snr,len(train)),atol=1e-6)
      train_spec=spectrogram(np.concatenate([train_wave,noisy]))
      y=np.tile(np.repeat([r['label'] for r in train],20),2)
      val_views=noisy_views(val_wave,pools['validation'],picks['validation'])
      # Both methods see exactly the same clean and noisy source waveforms.
      mu=train_spec.mean(axis=(0,2),keepdims=True); sd=np.maximum(train_spec.std(axis=(0,2),keepdims=True),1e-6)
      xt=torch.from_numpy(((train_spec-mu)/sd)[:,None,:,:].astype(np.float32)); yt=torch.from_numpy(y).long()
      bincount=np.bincount(y,minlength=5); weights=torch.tensor(len(y)/(5*bincount),dtype=torch.float32)
      scaler=StandardScaler().fit(stats(train_spec)); zx=scaler.transform(stats(train_spec))
      sample_weight=len(y)/(5*bincount[y]); lr_candidates=[]
      with threadpool_limits(limits=2):
       for c in CS:
        lr=LogisticRegression(C=c,max_iter=3000,tol=1e-4,solver='lbfgs',random_state=2026)
        lr.fit(zx,y,sample_weight=sample_weight); assert lr.n_iter_.max()<3000
        score,_,_=evaluate_views(val,val_views,lambda z:lr_probs(lr,scaler,z))
        lr_candidates.append((score,c,lr))
      best_lr=sorted(lr_candidates,key=lambda a:(-a[0],a[1]))[0]
      np.savez(fdir/'lr_params.npz',coef=best_lr[2].coef_,intercept=best_lr[2].intercept_,classes=best_lr[2].classes_,mean=scaler.mean_,scale=scaler.scale_)
      atomic_json(fdir/'lr_selection.json',{'selected_C':best_lr[1],'validation_score':best_lr[0],
        'candidates':[{'C':c,'score':score} for score,c,_ in lr_candidates]})
      np.savez(fdir/'cnn_scaler.npz',mean=mu,scale=sd)
      histories=[]
      def fit(seed,rate):
        tag=f'seed_{seed}_lr_{rate}'
        history_path=fdir/(tag+'.json'); ckpt=fdir/(tag+'.pt')
        if history_path.exists() and ckpt.exists():
            data=json.loads(history_path.read_text(encoding='utf-8'))
            assert data['checkpoint_sha256']==sha256(ckpt)
            return data
        model=model_new(seed); opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=0.0001)
        loss_fn=torch.nn.CrossEntropyLoss(weight=weights); best=-1.; best_epoch=0; rows=[]
        generator=torch.Generator().manual_seed(seed)
        for epoch in range(1,EPOCHS+1):
          t=time.perf_counter(); model.train(); perm=torch.randperm(len(yt),generator=generator); losses=[]
          for idx in perm.split(32):
            if len(idx)<2: continue
            opt.zero_grad(set_to_none=True); loss=loss_fn(model(xt[idx]),yt[idx]); loss.backward(); opt.step()
            if not torch.isfinite(loss): raise ValueError('non-finite training loss')
            losses.append(float(loss.detach()))
          score,by_condition,_=evaluate_views(val,val_views,lambda z:cnn_probs(model,z,mu,sd))
          rows.append({'epoch':epoch,'loss':float(np.mean(losses)),'validation_score':score,'seconds':time.perf_counter()-t})
          if score>best:
            best=score;best_epoch=epoch
            tmp=ckpt.with_suffix('.pt.tmp'); torch.save(model.state_dict(),tmp);os.replace(tmp,ckpt)
          if epoch%5==0: print(f'fold={fold} seed={seed} lr={rate} epoch={epoch}/{EPOCHS} loss={rows[-1]["loss"]:.4f} val={score:.4f} best={best:.4f}',flush=True)
        data={'seed':seed,'learning_rate':rate,'best_epoch':best_epoch,'best_validation_score':best,
              'checkpoint_sha256':sha256(ckpt),'epochs':rows}
        atomic_json(history_path,data)
        return data
      # Compare learning rates on the first seed, then use the chosen LR for other seeds.
      for rate in LRS: histories.append(fit(SEEDS[0],rate))
      rate=sorted(histories,key=lambda r:(-r['best_validation_score'],r['learning_rate']))[0]['learning_rate']
      for seed in SEEDS[1:]: histories.append(fit(seed,rate))
      atomic_json(fdir/'complete.json',{'fold':fold,'selected_learning_rate':rate,'noise_receipt':noise_audit,
          'runs':[{'seed':h['seed'],'lr':h['learning_rate'],'best_epoch':h['best_epoch'],'score':h['best_validation_score']} for h in histories]})
      print(f'fold={fold} complete selected_lr={rate}',flush=True)
    if args.smoke:
      atomic_json(out/'SMOKE_COMPLETE.json',{'complete_folds':1,'outer_test_predictions_generated':False,'script_sha256':script_hash})
      print('SMOKE COMPLETE; outer scoring not started',flush=True)
    else:
      atomic_json(out/'TRAINING_COMPLETE.json',{'complete_folds':5,'outer_test_predictions_generated':False,'script_sha256':script_hash})
      print('ALL FIVE FOLDS TRAINED; outer scoring not started',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--uored-data',type=Path,required=True)
    p.add_argument('--noise-data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',action='store_true',help='one fold, one seed, one LR, one epoch; separate output required')
    args=p.parse_args()
    if args.smoke:
      global SEEDS,LRS,EPOCHS
      SEEDS=(2026,);LRS=(0.0003,);EPOCHS=1
    meta,checks,fault=read_manifest(args.uored_data)
    do_train(args,meta,checks,fault)

if __name__=='__main__':main()
