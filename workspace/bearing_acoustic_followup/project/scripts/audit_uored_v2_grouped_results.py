#!/usr/bin/env python3
"""Audit frozen UORED v2 outer-development predictions and paired metrics.

The bootstrap resamples physical bearings within fault families, retaining all
record states and averaging technical repeats before resampling. It is
conditional on these fitted models and the historically exposed data.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
import run_uored_v2_grouped_baselines as train
from audit_uored_v2_training_artifacts import audit_run


def metrics(cm):
    cm=np.asarray(cm,dtype=float)
    true=cm.sum(axis=1); predicted=cm.sum(axis=0); diagonal=np.diag(cm)
    recall=np.divide(diagonal,true,out=np.zeros(5),where=true>0)
    f1=np.divide(2*diagonal,true+predicted,out=np.zeros(5),where=(true+predicted)>0)
    return {'macro_f1':float(f1.mean()),'balanced_accuracy':float(recall.mean()),
            'class_recall':recall.tolist(),
            'healthy_false_alarm':float(1-recall[0]) if true[0] else None,
            'fault_to_healthy':float(cm[1:,0].sum()/true[1:].sum()) if true[1:].sum() else None}


def grouped_blocks(rows, expected):
    blocks={}
    for row in rows:
        key=(row['model'],row['condition'],row['fold'])
        records=row['record_predictions']; ref=expected[row['fold']]
        assert [(r['bearing_id'],r['label']) for r in records]==ref
        y=np.array([r['label'] for r in records]); p=np.array([r['predicted'] for r in records])
        assert np.all((p>=0)&(p<5))
        cm=confusion_matrix(y,p,labels=range(5))
        assert cm.tolist()==row['confusion_matrix']
        score=f1_score(y,p,labels=range(5),average='macro',zero_division=0)
        assert abs(score-row['macro_f1'])<1e-12
        for record in records:
            bid=record['bearing_id']; k=(row['model'],row['condition'],bid)
            one=np.zeros((5,5));one[record['label'],record['predicted']]=1
            blocks.setdefault(k,[]).append(one)
    # Sum recordings within each technical repeat, then average over seed/noise repeats.
    out={}
    for (model,condition,bid),values in blocks.items():
        repeat_factor=(1 if model=='lr' else 3)*(1 if condition=='clean' else 3)
        assert len(values)==3*repeat_factor
        out[(model,condition,bid)]=sum(values)/repeat_factor
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--uored-data',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    args=p.parse_args()
    result_file=args.run/'outer_development_predictions.json'
    result=json.loads(result_file.read_text(encoding='utf-8'))
    protocol=json.loads((args.run/'protocol.json').read_text(encoding='utf-8'))
    training_audit=audit_run(args.run)
    assert result['training_script_sha256']==protocol['script_sha256']
    eval_path=Path(__file__).with_name('evaluate_uored_v2_grouped_baselines.py')
    assert train.sha256(eval_path)==result['evaluation_script_sha256']
    assert train.sha256(args.uored_data.parent/'download_manifest.json')==protocol['uored_manifest_sha256']
    meta,_,fault=train.read_manifest(args.uored_data)
    expected={f:[(r['bid'],r['label']) for r in train.split(meta,fault,f)[2]] for f in range(5)}
    rows=result['rows'];assert len(rows)==140
    keys=[(r['model'],r['condition'],r['fold'],r['seed'],r['repeat']) for r in rows]
    assert len(keys)==len(set(keys))
    for fold in range(5):
      for model in ('lr','resnet18'):
       seeds=[None] if model=='lr' else list(train.SEEDS)
       for condition in train.CONDITIONS:
        for seed in seeds:
         for rep in range(1 if condition=='clean' else train.REPEATS):
          assert (model,condition,fold,seed,rep) in keys
    blocks=grouped_blocks(rows,expected)
    assert len(blocks)==2*3*20
    rng=np.random.default_rng(20261206)
    summaries={}; deltas={}; ids=sorted({r['bid'] for r in meta})
    bootstrap_ids=[[rng.choice(fault[c],size=5,replace=True) for c in train.LABELS[1:]] for _ in range(2000)]
    for condition in train.CONDITIONS:
        by_model={}
        for model in ('lr','resnet18'):
            cm=sum(blocks[(model,condition,b)] for b in ids)
            aggregate=metrics(cm)
            fold_scores=[np.mean([r['macro_f1'] for r in rows if r['model']==model and r['condition']==condition and r['fold']==f]) for f in range(5)]
            aggregate['mean_fold_macro_f1']=float(np.mean(fold_scores))
            aggregate['fold_macro_f1']=[float(x) for x in fold_scores]
            aggregate['mean_confusion_matrix']=cm.tolist()
            by_model[model]=aggregate
        differences=[]
        for groups in bootstrap_ids:
            sample=[int(x) for group in groups for x in group]
            l=metrics(sum(blocks[('lr',condition,b)] for b in sample))['macro_f1']
            c=metrics(sum(blocks[('resnet18',condition,b)] for b in sample))['macro_f1']
            differences.append(c-l)
        summaries[condition]=by_model
        deltas[condition]={
          'resnet18_minus_lr_pooled_macro_f1':by_model['resnet18']['macro_f1']-by_model['lr']['macro_f1'],
          'resnet18_minus_lr_mean_fold_macro_f1':by_model['resnet18']['mean_fold_macro_f1']-by_model['lr']['mean_fold_macro_f1'],
          'paired_bearing_stratified_bootstrap_95_percentile':np.percentile(differences,[2.5,97.5]).tolist(),
          'positive_fold_count':sum(a>b for a,b in zip(by_model['resnet18']['fold_macro_f1'],by_model['lr']['fold_macro_f1']))}
    payload={'scope':'UORED grouped development, historical exposure; not confirmation',
      'source_result_sha256':train.sha256(result_file),'audit_script_sha256':train.sha256(Path(__file__)),
      'training_artifact_audit':training_audit,
      'rows_checked':len(rows),'verified_record_manifest_alignment':True,'physical_bearings':20,
      'technical_repeats_are_not_independent_bearings':True,
      'bootstrap':'2000 paired resamples; within each fault family sample 5 bearings with replacement; all states together; predictions fixed',
      'limitations':['Conditional on fitted models and known development data; not corrected for historical model exploration.',
                     'Fault family is associated with load and/or manufacturer; grouped split does not remove these confounders.'],
      'summaries':summaries,'paired_deltas':deltas}
    train.atomic_json(args.run/'outer_development_audit.json',payload)
    print(json.dumps(payload,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
