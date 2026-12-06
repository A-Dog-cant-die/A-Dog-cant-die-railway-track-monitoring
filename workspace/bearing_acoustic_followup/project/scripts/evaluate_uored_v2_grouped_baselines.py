#!/usr/bin/env python3
"""Evaluate frozen UORED v2 baselines after all five training folds finish."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import f1_score, confusion_matrix

import run_uored_v2_grouped_baselines as train
from run_uored_v2_preflight import sha256

def lr_probs(params, arr):
    z=(train.stats(arr)-params['mean'])/params['scale']
    scores=z @ params['coef'].T + params['intercept']
    probs=softmax(scores,axis=1)
    assert params['classes'].tolist()==list(range(5))
    return probs.reshape(-1,20,5).mean(axis=1)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--uored-data',type=Path,required=True)
    p.add_argument('--noise-data',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    args=p.parse_args(); run=args.run
    protocol=json.loads((run/'protocol.json').read_text(encoding='utf-8'))
    done=json.loads((run/'TRAINING_COMPLETE.json').read_text(encoding='utf-8'))
    assert done['complete_folds']==5 and not done['outer_test_predictions_generated']
    assert sha256(Path(train.__file__))==protocol['script_sha256']==done['script_sha256']
    assert sha256(Path(train.__file__).with_name('run_uored_v2_preflight.py'))==protocol['preflight_sha256']
    assert sha256(Path(train.__file__).with_name('run_uored_matched_noise_frontend.py'))==protocol['imported_noise_script_sha256']
    assert sha256(args.uored_data.parent/'download_manifest.json')==protocol['uored_manifest_sha256']
    assert sha256(args.noise_data/'noise_manifest.csv')==protocol['noise_manifest_sha256']
    meta,checks,fault=train.read_manifest(args.uored_data)
    torch.set_num_threads(4)
    rows=[]; started=time.perf_counter()
    for fold in range(5):
      fdir=run/f'fold_{fold}'; complete=json.loads((fdir/'complete.json').read_text(encoding='utf-8'))
      _,_,test=train.split(meta,fault,fold)
      pools,noise_receipt=train.load_noise_pools(args.noise_data,fold)
      _,_,picks=train.assignments(pools,fold)
      test_waves=train.waves(test,checks)
      views=train.noisy_views(test_waves,pools['test'],picks['test'])
      y=np.asarray([r['label'] for r in test])
      lr=np.load(fdir/'lr_params.npz')
      scaler=np.load(fdir/'cnn_scaler.npz'); mu,sd=scaler['mean'],scaler['scale']
      models=[('lr',None,None)]
      for seed in train.SEEDS:
        rate=complete['selected_learning_rate']
        tag=f'seed_{seed}_lr_{rate}'
        info=json.loads((fdir/(tag+'.json')).read_text(encoding='utf-8'))
        ckpt=fdir/(tag+'.pt'); assert sha256(ckpt)==info['checkpoint_sha256']
        model=train.model_new(seed);model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True))
        models.append(('resnet18',seed,model))
      for name,seed,model in models:
       for condition in train.CONDITIONS:
        for repeat,arr in enumerate(views[condition]):
         prob=lr_probs(lr,arr) if name=='lr' else train.cnn_probs(model,arr,mu,sd)
         pred=prob.argmax(axis=1)
         cm=confusion_matrix(y,pred,labels=range(5))
         assert cm.sum()==12 and cm.sum(axis=1).tolist()==[4,2,2,2,2]
         f1=float(f1_score(y,pred,labels=range(5),average='macro',zero_division=0))
         rows.append({'fold':fold,'model':name,'seed':seed,'condition':condition,'repeat':repeat,
                      'macro_f1':f1,'confusion_matrix':cm.tolist(),
                      'record_predictions':[{'bearing_id':r['bid'],'label':int(a),'predicted':int(b)}
                                            for r,a,b in zip(test,y,pred)]})
      print(f'outer evaluation fold={fold} complete',flush=True)
    assert len(rows)==5*4*(1+3+3)
    summaries=[]
    for model in ('lr','resnet18'):
     for condition in train.CONDITIONS:
      sel=[r for r in rows if r['model']==model and r['condition']==condition]
      fold_means=[float(np.mean([r['macro_f1'] for r in sel if r['fold']==f])) for f in range(5)]
      summaries.append({'model':model,'condition':condition,'mean_fold_macro_f1':float(np.mean(fold_means)),
                        'fold_mean_macro_f1':fold_means})
    output={'scope':'previously exposed UORED grouped development evaluation; not independent confirmation',
            'training_script_sha256':protocol['script_sha256'],'evaluation_script_sha256':sha256(Path(__file__)),
            'summaries':summaries,'rows':rows,'elapsed_seconds':time.perf_counter()-started}
    train.atomic_json(run/'outer_development_predictions.json',output)
    print('OUTER DEVELOPMENT EVALUATION COMPLETE',flush=True)

if __name__=='__main__':main()
