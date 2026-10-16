"""Independent serialized-prediction, preprocessing, objective and ledger audit."""
from __future__ import annotations
import argparse, collections, hashlib, json, pickle, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from audit_v11_baseline import metrics, signature, sha

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,o):Path(p).write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def transform(b,x):
    a=x[:,b['keep']]
    if b.get('asinh_scale') is not None:a=np.arcsinh(a/b['asinh_scale'])
    z=(a-b['mean'])/b['scale']
    if b.get('clip_z'):z=np.clip(z,-b['clip_z'],b['clip_z'])
    if b.get('components') is not None:z=z@b['components'].T
    return z
def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',required=True,type=Path);p.add_argument('--plan',default='protocol/ROUND1_STABILITY_FREEZE.json');p.add_argument('--tag',default='R1');a=p.parse_args();r=a.run_root.resolve()
    out=r/'audit'/f'{a.tag}_TRIALS_INDEPENDENT_AUDIT.json';assert not out.exists()
    plan=read(r/a.plan);base=read(r/'PROTOCOL_FREEZE.json')
    for rel,expected in {**base['code_sha256'],**plan.get('additional_code_sha256',{})}.items():assert sha(r/rel)==expected,rel
    for rel,entry in read(r/'INPUT_SHA256.json').items():assert sha(r/rel)==entry['sha256'],rel
    s=pd.read_csv(r/'inputs/split_manifest.csv',float_precision='round_trip');tr0=s[s.side=='training'];ev=s[s.side=='evaluation'].sort_values('variant_id')
    assert (len(tr0),int(tr0.label.sum()),len(ev),int(ev.label.sum()))==(112,91,251,160)
    mats={name:np.load(r/'inputs'/f'{name}.npy') for name in ['RAW','PCA_COMPONENT']}
    def matrix(df,branch):
        ix=df.matrix_row_index.to_numpy(int);raw=mats['RAW'][ix].astype(float)
        return raw if branch=='RAW' else np.concatenate([raw,mats['PCA_COMPONENT'][ix].astype(float)],axis=1)
    ledger=[json.loads(line) for line in (r/'fit_ledger.jsonl').read_text().splitlines() if line.strip()]
    count=collections.Counter(x['trial_id'] for x in ledger);rows=[];receipt_hashes={}
    refs={(x['branch'],x['draw_id']):read(r/x['receipt']) for x in read(r/'reference/BASELINE_REGISTRY.json')}
    with threadpool_limits(limits=2):
      for spec in plan['trials']:
        tid=spec['trial_id'];q=read(r/'trials'/f'{tid}.json');receipt_hashes[tid]=sha(r/'trials'/f'{tid}.json')
        assert q['spec']==spec and q['plan_sha256']==sha(r/a.plan)
        assert q['status'] in ['success','reused','failed'] and count[tid]==q['fit_calls']
        assert q['input_manifest_sha256']==sha(r/'INPUT_SHA256.json')
        if q['status']=='failed':
            rows.append(dict(trial_id=tid,status='failed',fit_calls=q['fit_calls'],error=q.get('error')));continue
        for stem in ['prediction','model']:assert sha(r/q[stem+'_file'])==q[stem+'_sha256']
        pred=pd.read_csv(r/q['prediction_file'],float_precision='round_trip');assert pred.trial_id.eq(tid).all()
        for col in pred.columns:
            if col in ev.columns:assert pred[col].tolist()==ev[col].tolist(),(tid,col)
        calculated=metrics(pred)
        for k,v in calculated.items():assert np.isclose(v,q['metrics'][k],rtol=0,atol=1e-12),(tid,k)
        tr=tr0[tr0.variant_id.isin(spec['training_ids'])];assert signature(tr.variant_id)==signature(spec['training_ids'])==q['training_signature']
        assert not set(tr.variant_id)&set(ev.variant_id)
        x=matrix(tr,spec['branch']);xe=matrix(ev,spec['branch']);fitx=matrix(tr0,spec['branch']) if spec.get('scaler_scope')=='training112_unlabeled' else x
        with (r/q['model_file']).open('rb') as f:b=pickle.load(f)
        keep=fitx.std(0)>1e-6*np.maximum(1,np.abs(fitx.mean(0)));assert np.array_equal(b['keep'],keep),(tid,'keep')
        aa=fitx[:,keep]
        if spec.get('asinh'):
            scale=np.maximum(np.median(np.abs(aa),axis=0),1e-6*np.maximum(1,np.abs(aa.mean(0))))
            assert np.array_equal(b['asinh_scale'],scale);aa=np.arcsinh(aa/scale)
        else:assert b.get('asinh_scale') is None
        assert np.array_equal(b['mean'],aa.mean(0)) and np.array_equal(b['scale'],aa.std(0)),(tid,'training_only_scaler')
        if spec.get('pca_variance'):
            za=(aa-aa.mean(0))/aa.std(0);_,sv,vh=np.linalg.svd(za,full_matrices=False)
            k=int(np.searchsorted(np.cumsum(sv**2)/np.sum(sv**2),spec['pca_variance'])+1)
            assert np.allclose(b['components'].T@b['components'],vh[:k].T@vh[:k],rtol=0,atol=1e-10),(tid,'PCA')
        else:assert b.get('components') is None
        z=transform(b,x);ze=transform(b,xe);w=b['estimator'].coef_.ravel();intercept=np.asarray(getattr(b['estimator'],'intercept_',0)).ravel()
        independent_score=ze@w+intercept[0];score_error=float(np.max(np.abs(independent_score-pred.score)))
        assert score_error<=1e-12,(tid,'model_score',score_error)
        kkt=None;objective=None
        if spec['model']!='lda':
            y=tr.label.to_numpy(int);dates=tr.calendar_date.to_numpy()
            C=spec['C']*(len(np.unique(dates))/32)**spec.get('support_power',0)
            if spec.get('date_centroids'):
                ud=np.unique(dates);z=np.array([z[dates==d].mean(0) for d in ud]);y=np.array([y[dates==d][0] for d in ud]);dates=ud
            pp=y==1;nn=y==0;dif=np.array([zp-zn for zp in z[pp] for zn in z[nn]])
            dp=dates[pp];dn=dates[nn];up=np.unique(dp);un=np.unique(dn);P=len(dif)
            qpair=np.array([P/(len(up)*len(un)*np.count_nonzero(dp==da)*np.count_nonzero(dn==db)) for da in dp for db in dn])
            blend=spec.get('date_blend',1);qpair=blend*qpair+(1-blend)*np.ones(P)
            l1=spec['l1_ratio']/(C*3822);l2=(1-spec['l1_ratio'])/(C*3822);loss=np.logaddexp(0,-dif@w)
            if spec.get('dro_tau'):
                names=np.array([str(da)+'|'+str(db) for da in dp for db in dn]);unique=np.unique(names)
                group_losses=np.array([loss[names==g].mean() for g in unique]);tau=spec['dro_tau'];mx=group_losses.max()
                probability=np.exp((group_losses-mx)/tau);probability/=probability.sum()
                weights=np.zeros(P)
                for g,prob in zip(unique,probability):weights[names==g]=prob/np.count_nonzero(names==g)
                smooth=tau*(np.log(np.exp((group_losses-mx)/tau).sum())-np.log(len(unique)))+mx
            else:weights=qpair/P;smooth=np.dot(weights,loss)
            gradient=-(dif.T@(weights*expit(-dif@w)))+l2*w
            kkt=float(np.max(np.where(w!=0,np.abs(gradient+l1*np.sign(w)),np.maximum(np.abs(gradient)-l1,0))))
            objective=float(smooth+.5*l2*(w@w)+l1*np.abs(w).sum())
            source=refs[(spec['branch'],spec['draw_id'])] if q['status']=='reused' else q
            if 'kkt_max' not in source:
                ancestor=source['reused_from'];path=r/'audit/reference_numerical_ancestry'/f'{ancestor}.json'
                assert sha(path)==read(r/'audit/reference_numerical_ancestry/RECEIPT.json')[ancestor]['sha256']
                source=read(path)
            assert np.isclose(kkt,source['kkt_max'],rtol=0,atol=1e-10),(tid,'kkt')
            assert np.isclose(objective,source['objective_value'],rtol=0,atol=1e-10),(tid,'objective')
            expected_eligible=bool(source['optimizer_success'] and kkt<=1e-4)
            assert expected_eligible==q['numerically_eligible']
        else:assert np.isfinite(w).all()
        rows.append(dict(trial_id=tid,status=q['status'],method_id=spec['method_id'],branch=spec['branch'],draw_id=spec['draw_id'],
                         fit_calls=q['fit_calls'],numerically_eligible=q['numerically_eligible'],prediction_sha256=q['prediction_sha256'],
                         model_score_max_abs_error=score_error,independent_kkt_max=kkt,independent_objective=objective,**calculated))
    table=r/'audit'/f'{a.tag}_TRIALS_INDEPENDENT_READBACK.csv';pd.DataFrame(rows).to_csv(table,index=False,float_format='%.17g')
    result=dict(status='passed',utc=datetime.now(timezone.utc).isoformat(),plan_file=a.plan,plan_sha256=sha(r/a.plan),registered_trials=len(rows),
      status_counts=dict(collections.Counter(x['status'] for x in rows)),scope_fit_calls=sum(x['fit_calls'] for x in rows),
      successful_prediction_metric_readbacks=sum(x['status']!='failed' for x in rows),
      ineligible_trials=[x['trial_id'] for x in rows if x['status']!='failed' and not x['numerically_eligible']],
      models_prediction_recomputed=True,preprocessor_training_scope_verified=True,independent_KKT_recomputed=True,
      fixed_evaluation=[251,160,56,36],training_members_unchanged=True,original_input_hashes_unchanged=True,
      trial_receipt_sha256=receipt_hashes,readback_table_sha256=sha(table),audit_fit_calls=0,script_sha256=sha(__file__))
    write(out,result);print(json.dumps({k:result[k] for k in ['status','registered_trials','status_counts','scope_fit_calls','ineligible_trials']}))
if __name__=='__main__':main()
