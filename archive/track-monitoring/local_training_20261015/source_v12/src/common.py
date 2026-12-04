"""Independent v7 record evaluation. Never imports legacy pipelines."""
import os, json, hashlib, time, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

M_COLS=['c1_sample_count','stored_acc_samp','GPS_raw_point_count','same_direction_raw_reference_p95_m','same_direction_raw_fraction_points_within50m','same_direction_raw_reference_span_fraction']
META=['variant_id','pass_id','calendar_date','direction','label','candidate_event_ids_set_json','target_event_ids_set_json','gps_numeric_group_sha256','joint_c1_c2_c3_numeric_sha256','acquisition_split_group']
def now(): return datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def jhash(x): return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)
def append(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf-8') as f:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n');f.flush()
def signature(ids): return hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()
def quality(df):
    x=df[M_COLS].to_numpy(dtype=float,copy=True);assert (x[:,:3]>0).all();x[:,:3]=np.log(x[:,:3]);return x
def cohort(project):
    v3=Path(project)/'rail_frontend_screening_20261013_v3'
    s=pd.read_csv(v3/'inputs/split_manifest.csv',float_precision='round_trip')
    idx=pd.read_csv(v3/'features/index.csv').set_index('variant_id')
    assert s.variant_id.is_unique and idx.index.is_unique
    assert idx.loc[s.variant_id,'matrix_row_index'].tolist()==s.matrix_row_index.tolist()
    tr=s[s.side.eq('training')].copy();ev=s[s.side.eq('evaluation')].sort_values('variant_id').copy()
    assert len(tr)==112 and tr.label.sum()==91 and len(ev)==251 and ev.label.sum()==160
    assert not set(tr.variant_id)&set(ev.variant_id)
    return tr,ev
def metric(df,score):
    s=np.asarray(score,dtype=float);y=df.label.to_numpy(dtype=int)
    assert len(df)==251 and df.variant_id.is_unique and y.sum()==160 and np.isfinite(s).all()
    assert df.groupby('calendar_date').label.nunique().eq(1).all()
    dates=df.calendar_date;w=(1/dates.map(dates.value_counts())).to_numpy()
    z=pd.DataFrame({'date':dates.to_numpy(),'y':y,'s':s}).groupby('date').agg(y=('y','first'),s=('s',lambda v:v.iloc[0] if v.eq(v.iloc[0]).all() else v.mean()))
    assert len(z)==56 and z.y.sum()==36
    cut=np.sort(s)[-26];above=s>cut;ties=s==cut;sel=above.astype(float)+ties*(26-int(above.sum()))/int(ties.sum())
    return dict(pooled_AP=float(average_precision_score(y,s)),ROC_AUC=float(roc_auc_score(y,s)),date_equal_weight_AP=float(average_precision_score(y,s,sample_weight=w)),date_decision_AP=float(average_precision_score(z.y,z.s)),top26_negative_weight=float(sel[y==0].sum()),n=251,positive=160,dates=56,positive_dates=36,prevalence=float(y.mean()))
def save_prediction(out,spec,ev,score,score_type):
    p=out/'predictions'/(spec['trial_id']+'.csv');p.parent.mkdir(parents=True,exist_ok=True)
    assert not p.exists(),str(p)
    d=ev[META].copy();d['score']=np.asarray(score,dtype=np.float64);d['trial_id']=spec['trial_id'];d['score_type']=score_type
    before=metric(d,d.score);d.to_csv(p,index=False,float_format='%.17g')
    back=pd.read_csv(p,float_precision='round_trip')
    for c in META:assert back[c].tolist()==ev[c].tolist(),c
    assert back.trial_id.eq(spec['trial_id']).all() and back.score_type.eq(score_type).all()
    assert np.array_equal(back.score.to_numpy(),d.score.to_numpy())
    after=metric(back,back.score)
    for k,v in before.items(): assert np.isclose(v,after[k],rtol=0,atol=1e-12),k
    return dict(prediction_file=p.relative_to(out).as_posix(),prediction_sha256=sha(p),metrics=after,readback_verified=True)
def verify_inputs(out):
    state=read(out/'INPUT_FREEZE.json');root=Path(state['local_project_root'])
    for r,h in state['files'].items():assert sha(root/r)==h,r
def registry(out):
    rs=[read(p) for p in sorted((out/'trials').glob('*.json'))]
    pd.DataFrame([{**{k:v for k,v in r.items() if not isinstance(v,(list,dict))},**r.get('metrics',{})} for r in rs]).to_csv(out/'trial_registry.csv',index=False,float_format='%.17g')

