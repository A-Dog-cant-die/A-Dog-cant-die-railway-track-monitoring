"""R2 independent predictions, ensemble state, pair objective and fit accounting."""
from __future__ import annotations
import argparse,collections,json,pickle
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from audit_v11_baseline import metrics,signature,sha
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def transform(b,x):
    a=x[:,b['keep']]
    if b.get('asinh_scale') is not None:a=np.arcsinh(a/b['asinh_scale'])
    z=(a-b['mean'])/b['scale']
    if b.get('clip_z'):z=np.clip(z,-b['clip_z'],b['clip_z'])
    if b.get('post')=='support_asinh' and b['post_alpha']>0:z=np.arcsinh(b['post_alpha']*z)/b['post_alpha']
    if b.get('post')=='softclip8':z=8*np.tanh(z/8)
    assert b.get('components') is None
    return z
def child_audit(b,x,xe,y,dates,spec,source):
    keep=x.std(0)>1e-6*np.maximum(1,np.abs(x.mean(0)));assert np.array_equal(b['keep'],keep)
    aa=x[:,keep];assert np.array_equal(b['mean'],aa.mean(0)) and np.array_equal(b['scale'],aa.std(0))
    assert b.get('asinh_scale') is None
    if spec.get('post'):
        if spec['post']=='support_asinh' and len(np.unique(dates))==32:
            assert b.get('post') in [None,'support_asinh']
        else:assert b['post']==spec['post'] and b['post_alpha']==max(0.,1-len(np.unique(dates))/32.)
    assert b.get('clip_z')==spec.get('clip_z')
    z=transform(b,x);ze=transform(b,xe);w=b['estimator'].coef_.ravel();score=ze@w;training_score=z@w
    pp=y==1;nn=y==0;dp=dates[pp];dn=dates[nn];up=np.unique(dp);un=np.unique(dn)
    dif=np.array([zp-zn for zp in z[pp] for zn in z[nn]]);P=len(dif)
    q=np.array([P/(len(up)*len(un)*np.count_nonzero(dp==a)*np.count_nonzero(dn==c)) for a in dp for c in dn])
    if spec.get('date_multiplier'):
        weight=spec['date_multiplier'];mul=np.array([weight[str(d)] for d in dates]);q=q*(mul[pp,None]*mul[None,nn]).ravel();q/=q.mean()
    assert np.isfinite(q).all() and (q>0).all() and np.isclose(q.mean(),1,rtol=0,atol=1e-12)
    l1=spec['l1_ratio']/(spec['C']*3822);l2=(1-spec['l1_ratio'])/(spec['C']*3822)
    gradient=-(dif.T@(q*expit(-dif@w)))/P+l2*w
    kkt=float(np.max(np.where(w!=0,np.abs(gradient+l1*np.sign(w)),np.maximum(np.abs(gradient)-l1,0))))
    objective=float(np.dot(q,np.logaddexp(0,-dif@w))/P+.5*l2*(w@w)+l1*np.abs(w).sum())
    assert np.isclose(kkt,source['kkt_max'],rtol=0,atol=1e-10)
    assert np.isclose(objective,source['objective_value'],rtol=0,atol=1e-10)
    eligible=bool(source['optimizer_success'] and kkt<=1e-4);assert eligible==source['numerically_eligible']
    return score,training_score,dict(kkt=kkt,objective=objective,numerically_eligible=eligible,dimensions=len(w))
def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);p.add_argument('--plan',default='protocol/ROUND2_STABILITY_FREEZE.json');p.add_argument('--tag',default='R2');a=p.parse_args();r=a.run_root.resolve()
    out=r/'audit'/f'{a.tag}_TRIALS_INDEPENDENT_AUDIT.json';assert not out.exists()
    plan=read(r/a.plan);base=read(r/'PROTOCOL_FREEZE.json')
    for rel,h in {**base['code_sha256'],**plan.get('additional_code_sha256',{})}.items():assert sha(r/rel)==h,rel
    for rel,q in read(r/'INPUT_SHA256.json').items():assert sha(r/rel)==q['sha256'],rel
    s=pd.read_csv(r/'inputs/split_manifest.csv',float_precision='round_trip');tr0=s[s.side=='training'];ev=s[s.side=='evaluation'].sort_values('variant_id')
    assert (len(tr0),int(tr0.label.sum()),len(ev),int(ev.label.sum()))==(112,91,251,160)
    mats={k:np.load(r/'inputs'/f'{k}.npy') for k in ['RAW','PCA_COMPONENT']}
    def matrix(df,branch):
        ix=df.matrix_row_index.to_numpy(int);a=mats['RAW'][ix].astype(float)
        return a if branch=='RAW' else np.concatenate([a,mats['PCA_COMPONENT'][ix].astype(float)],axis=1)
    ledger=[json.loads(x) for x in (r/'fit_ledger.jsonl').read_text().splitlines() if x.strip()];count=collections.Counter(x['trial_id'] for x in ledger)
    refs={(x['branch'],x['draw_id']):read(r/x['receipt']) for x in read(r/'reference/BASELINE_REGISTRY.json')};rows=[];children=[];hashes={}
    with threadpool_limits(limits=2):
      for sp in plan['trials']:
        tid=sp['trial_id'];q=read(r/'trials'/f'{tid}.json');hashes[tid]=sha(r/'trials'/f'{tid}.json')
        assert q['spec']==sp and q['plan_sha256']==sha(r/a.plan)
        assert q['status'] in ['success','reused','failed'] and q['fit_calls']==count[tid]
        if q['status']=='failed':rows.append(dict(trial_id=tid,status='failed',fit_calls=q['fit_calls'],error=q.get('error')));continue
        for stem in ['prediction','model']:assert sha(r/q[stem+'_file'])==q[stem+'_sha256']
        pred=pd.read_csv(r/q['prediction_file'],float_precision='round_trip');assert pred.trial_id.eq(tid).all()
        for col in pred.columns:
            if col in ev.columns:assert pred[col].tolist()==ev[col].tolist(),(tid,col)
        met=metrics(pred)
        for key,value in met.items():assert np.isclose(value,q['metrics'][key],rtol=0,atol=1e-12),(tid,key)
        tr=tr0[tr0.variant_id.isin(sp['training_ids'])];assert signature(tr.variant_id)==signature(sp['training_ids'])==q['training_signature']
        x=matrix(tr,sp['branch']);xe=matrix(ev,sp['branch']);y=tr.label.to_numpy(int);dates=tr.calendar_date.to_numpy()
        with (r/q['model_file']).open('rb') as f:b=pickle.load(f)
        if q['status']=='reused':
            assert sp['method_id']=='Q01_support_asinh' and sp['draw_id']=='b100_r1'
            ref=refs[(sp['branch'],sp['draw_id'])];source=read(r/'audit/reference_numerical_ancestry'/f"{ref['reused_from']}.json")
            score,_,diag=child_audit(b,x,xe,y,dates,sp,source);children.append(dict(trial_id=tid,child_index=0,**diag))
        elif sp.get('ensemble_weights'):
            assert b['spec']==sp and len(b['members'])==len(b['score_scales'])==16 and len(q['member_fit_details'])==16
            scores=[];eligible=[]
            for i,(member,scale,details,weights) in enumerate(zip(b['members'],b['score_scales'],q['member_fit_details'],sp['ensemble_weights'])):
                child={k:v for k,v in sp.items() if k!='ensemble_weights'};child['date_multiplier']=weights
                assert member['spec']==child
                prediction,training,diag=child_audit(member,x,xe,y,dates,child,details)
                expected=float(training.std());expected=1. if expected<1e-12 else expected
                assert np.isclose(scale,expected,rtol=0,atol=1e-12) and scale==q['ensemble_score_scales'][i]
                scores.append(prediction/scale);eligible.append(diag['numerically_eligible']);children.append(dict(trial_id=tid,child_index=i,training_score_scale=scale,**diag))
            score=np.mean(scores,axis=0);assert all(eligible)==q['numerically_eligible']
        else:
            assert b['spec']==sp;score,_,diag=child_audit(b,x,xe,y,dates,sp,q);children.append(dict(trial_id=tid,child_index=0,**diag))
        error=float(np.max(np.abs(score-pred.score)));assert error<=1e-12,(tid,error)
        rows.append(dict(trial_id=tid,status=q['status'],method_id=sp['method_id'],branch=sp['branch'],draw_id=sp['draw_id'],
                         fit_calls=q['fit_calls'],numerically_eligible=q['numerically_eligible'],model_score_max_error=error,**met))
    table=r/'audit'/f'{a.tag}_TRIALS_INDEPENDENT_READBACK.csv';pd.DataFrame(rows).to_csv(table,index=False,float_format='%.17g')
    childtable=r/'audit'/f'{a.tag}_ENSEMBLE_MEMBER_KKT.csv';pd.DataFrame(children).to_csv(childtable,index=False,float_format='%.17g')
    result=dict(status='passed',utc=datetime.now(timezone.utc).isoformat(),plan_file=a.plan,plan_sha256=sha(r/a.plan),registered_trials=len(rows),status_counts=dict(collections.Counter(x['status'] for x in rows)),scope_fit_calls=sum(x['fit_calls'] for x in rows),prediction_readbacks=sum(x['status']!='failed' for x in rows),child_objective_KKT_checks=len(children),ineligible_trials=[x['trial_id'] for x in rows if x['status']!='failed' and not x['numerically_eligible']],fixed_evaluation=[251,160,56,36],all_member_preprocessors_and_scores_checked=True,training_only_score_scales_verified=True,unchanged_input_hashes=True,receipt_sha256=hashes,readback_table_sha256=sha(table),member_KKT_table_sha256=sha(childtable),audit_fit_calls=0,script_sha256=sha(__file__))
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps({k:result[k] for k in ['status','registered_trials','status_counts','scope_fit_calls','child_objective_KKT_checks','ineligible_trials']}))
if __name__=='__main__':main()
