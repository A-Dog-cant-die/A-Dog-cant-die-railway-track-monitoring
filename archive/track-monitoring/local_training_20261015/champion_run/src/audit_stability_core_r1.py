"""Independent mathematical/contract checks; no real model or optimizer fits."""
from __future__ import annotations
import argparse, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path, value): Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf8')

def independent_group_value(w, dif, groups, tau, l2):
    losses = np.array([np.logaddexp(0, -(dif[groups == g] @ w)).mean() for g in np.unique(groups)])
    mx = losses.max()
    return tau * (np.log(np.exp((losses - mx) / tau).sum()) - np.log(len(losses))) + mx + .5 * l2 * np.dot(w, w)

def finite_diff(fun, x, eps=1e-6):
    result = np.empty(len(x))
    for k in range(len(x)):
        plus, minus = x.copy(), x.copy()
        plus[k] += eps; minus[k] -= eps
        result[k] = (fun(plus)-fun(minus))/(2*eps)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);a=p.parse_args();r=a.run_root.resolve()
    output=r/'audit'/'R1_AMENDED_SOURCE_AND_GRADIENT_AUDIT.json';assert not output.exists()
    protocol=json.loads((r/'protocol/ROUND1_STABILITY_FREEZE.json').read_text())
    for rel, expected in {**protocol['code_sha256'],**protocol['additional_code_sha256']}.items(): assert sha(r/rel)==expected,rel
    sys.path.insert(0,str(r/'src'));import stability_core_r1 as core
    rng=np.random.default_rng(39127);grad_rows=[]
    for scale in [0.,.1,1.,20.]:
      for tau in [.05,.5,1.,10.]:
        dif=rng.normal(size=(17,7));groups=np.array([0]*2+[1]*8+[2]*4+[3]*3)
        w=rng.normal(size=7)*scale;l2=.10465724751439039
        value,gradient,losses,weights=core.group_loss_gradient(w,dif,groups,4,tau,l2)
        independent=independent_group_value(w,dif,groups,tau,l2)
        numeric=finite_diff(lambda v:independent_group_value(v,dif,groups,tau,l2),w)
        err=float(np.max(np.abs(gradient-numeric)))
        assert np.isclose(value,independent,rtol=0,atol=1e-12)
        assert np.allclose(gradient,numeric,rtol=2e-6,atol=2e-7),(scale,tau,err)
        assert np.isclose(weights.sum(),1,rtol=0,atol=1e-12)
        # Also verify the smooth u-v split used by constrained L-BFGS-B.
        uv=rng.uniform(.05,2,size=14);l1=.011628583057154487
        _,g,_,_=core.group_loss_gradient(uv[:7]-uv[7:],dif,groups,4,tau,l2)
        analytic_split=np.r_[g+l1,-g+l1]
        numeric_split=finite_diff(lambda v:independent_group_value(v[:7]-v[7:],dif,groups,tau,l2)+l1*v.sum(),uv)
        assert np.allclose(analytic_split,numeric_split,rtol=2e-6,atol=2e-7)
        grad_rows.append(dict(weight_scale=scale,tau=tau,gradient_max_error=err,split_gradient_max_error=float(np.max(np.abs(analytic_split-numeric_split)))))
    # Mean-date weighting equals equal mass for each positive/negative date pair.
    y=np.array([1]*5+[0]*4);dates=np.array(['a']*3+['b']*2+['c']*2+['d']*2)
    q,support=core.date_weights(y,dates);expected=[]
    for dp in dates[y==1]:
      for dn in dates[y==0]: expected.append(20/(4*(dates==dp).sum()*(dates==dn).sum()))
    assert np.array_equal(q,np.array(expected)) and support==2
    # Train path is observed through a stub objective, avoiding optimizer/model fitting.
    captures=[];hooks=[]
    class FakeEstimator:
      def __init__(self,dimension): self.coef_=np.zeros((1,dimension));self.intercept_=np.zeros(1)
      def decision_function(self,x): return x@self.coef_[0]
    def fake_pair(dif,weight,C,ratio,options):
      captures.append(dict(kind='pair',dif=dif.copy(),weight=weight.copy(),C=C,ratio=ratio))
      return FakeEstimator(dif.shape[1]),{'numerically_eligible':True}
    def fake_dro(dif,date,yy,C,ratio,tau):
      captures.append(dict(kind='dro',dif=dif.copy(),date=np.array(date),y=yy.copy(),C=C,ratio=ratio,tau=tau))
      return FakeEstimator(dif.shape[1]),{'numerically_eligible':True}
    class FakeLDA:
      def __init__(self,**kwargs): assert kwargs==dict(solver='lsqr',shrinkage='auto')
      def fit(self,z,yy):
        captures.append(dict(kind='lda',z=z.copy(),y=yy.copy()));self.coef_=np.zeros((1,z.shape[1]));return self
      def decision_function(self,z):return z@self.coef_[0]
    core.solve_pair_differences=fake_pair;core.dro_fit=fake_dro;core.LinearDiscriminantAnalysis=FakeLDA
    x=np.c_[rng.normal(size=(9,5)),np.full(9,3.)]
    unlab=np.r_[x,np.c_[rng.normal(8,2,size=(3,5)),np.full(3,3.)]]
    test=np.c_[rng.normal(100,4,size=(3,5)),np.full(3,3.)]
    contract_rows=[]
    for spec in protocol['round1_methods']:
      captures.clear();hooks.clear()
      bundle,details=core.train(x,y,dates,unlab,spec,lambda kind,n:hooks.append((kind,n)),protocol['full_training_harmonic_date_support'])
      fitx=unlab if spec.get('scaler_scope')=='training112_unlabeled' else x
      keep=fitx.std(0)>1e-6*np.maximum(1,np.abs(fitx.mean(0)))
      assert np.array_equal(bundle['keep'],keep)
      aa=fitx[:,keep]
      if spec.get('asinh'):
        factor=np.maximum(np.median(np.abs(aa),axis=0),1e-6*np.maximum(1,np.abs(aa.mean(0))))
        assert np.array_equal(bundle['asinh_scale'],factor);aa=np.arcsinh(aa/factor)
      assert np.array_equal(bundle['mean'],aa.mean(0)) and np.array_equal(bundle['scale'],aa.std(0))
      assert details['preprocessor_records']==len(fitx)
      if spec.get('pca_variance'):
        za=(aa-aa.mean(0))/aa.std(0);_,sv,vh=np.linalg.svd(za,full_matrices=False)
        k=np.searchsorted(np.cumsum(sv**2)/np.sum(sv**2),spec['pca_variance'])+1
        assert np.allclose(bundle['components'].T@bundle['components'],vh[:k].T@vh[:k],rtol=0,atol=1e-12)
      state_before={key:(val.copy() if isinstance(val,np.ndarray) else val) for key,val in bundle.items()}
      core.predict(bundle,test)
      for key,val in state_before.items():
        if isinstance(val,np.ndarray): assert np.array_equal(val,bundle[key])
      z=core.transform(bundle,x);capture=captures[-1]
      if spec.get('clip_z'):assert np.max(np.abs(core.transform(bundle,test)))<=spec['clip_z']
      if spec.get('model')!='lda':
        expected_C=spec['C']*(len(np.unique(dates))/32.)**spec.get('support_power',0)
        yy=y.copy();dd=dates.copy();weight=q.copy()
        if spec.get('date_centroids'):
          ud=np.unique(dates);z=np.array([z[dates==d].mean(0) for d in ud]);yy=np.array([y[dates==d][0] for d in ud]);dd=ud;weight=np.ones(4)
        expected_dif=np.array([zp-zn for zp in z[yy==1] for zn in z[yy==0]])
        assert np.array_equal(capture['dif'],expected_dif)
        if spec.get('dro_tau'):
          assert capture['C']==expected_C and np.array_equal(capture['date'],dd)
        else:
          blend=spec.get('date_blend',1);weight=blend*weight+(1-blend)*np.ones(len(weight))
          assert np.array_equal(capture['weight'],weight)
          assert capture['C']==expected_C*3822/(2*len(expected_dif))
      contract_rows.append(dict(method_id=spec['method_id'],preprocessor_scope=spec['scaler_scope'],synthetic_fitx_rows=len(fitx),hooks=hooks,passed=True))
    # Population and train-member register checked before pilot/results are used.
    source=pd.read_csv(r/'inputs/split_manifest.csv');tr=source[source.side=='training'];ev=source[source.side=='evaluation']
    assert (len(tr),int(tr.label.sum()),len(ev),int(ev.label.sum()))==(112,91,251,160)
    assert len(protocol['trials'])==252 and len({s['trial_id'] for s in protocol['trials']})==252
    for spec in protocol['trials']:
      assert set(spec['training_ids'])<=set(tr.variant_id)
      assert not set(spec['training_ids'])&set(ev.variant_id)
    # Static source review scope is recorded, including operational caveats.
    result=dict(status='passed_mathematical_and_training_contract_checks',utc=datetime.now(timezone.utc).isoformat(),
      protocol_sha256=sha(r/'protocol/ROUND1_STABILITY_FREEZE.json'),code_sha256={rel:sha(r/rel) for rel in {**protocol['code_sha256'],**protocol['additional_code_sha256']}},
      gradient_cases=grad_rows,synthetic_train_contract_cases=contract_rows,actual_optimizer_calls=0,actual_classifier_fits=0,
      source_review=dict(training_input_scope='members except explicitly separate P10/P11 training112_unlabeled; evaluation feature matrix is assembled only for prediction',
        date_weights='P/(positive_date_count*negative_date_count*positive_date_size*negative_date_size); each date pair equal total mass',
        support_C='C0*(member training date count/32)^power; full_support argument ignored; effective sample-row C cancels pair count in mean-loss regularization',
        centroids='Training transformed records averaged within training date; original record-level evaluation retained',
        dro='Smooth maximum over within-date-pair mean logistic losses; gradient independently finite-differenced including u-v elastic-net split',
        kkt='Signed active-coordinate residual and zero-coordinate subgradient interval; requires optimizer success and max residual <= 1e-4',
        forbidden_predictors='assemble uses only frozen signal matrices and matrix-row keys; evaluation labels/date and M do not enter predictor'),
      caveats=[
        'Runner status success does not by itself mean numerical eligibility; downstream ranking must require numerically_eligible true and retain ineligible results.',
        'The superseded full-label harmonic reference is retained in old JSON for traceability but new core ignores it; regularization uses member date count/32 only.',
        'No date-specific evaluation correction is registered; 2015 remains adaptively used development data.',
        'Interrupted status started is not auto-resumed by this frozen runner; retain failure and use a separately registered retry rather than overwrite.',
        'Gradient tests establish implementation consistency, not empirical robustness or independent validation.'
      ],script_sha256=sha(__file__))
    dump(output,result)
    pd.DataFrame(grad_rows).to_csv(r/'audit'/'R1_AMENDED_DRO_FINITE_DIFFERENCE.csv',index=False,float_format='%.17g')
    print(json.dumps(dict(status=result['status'],gradient_cases=len(grad_rows),max_gradient_error=max(x['gradient_max_error'] for x in grad_rows),synthetic_contract_cases=len(contract_rows),actual_fits=0)))

if __name__=='__main__':main()
