"""Check R2 frozen weights and inference semantics without optimizer fits."""
import argparse,hashlib,json,pickle,sys
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from audit_v11_baseline import sha

def main():
 p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);a=p.parse_args();r=a.run_root.resolve()
 out=r/'audit/R2_SOURCE_AND_ENSEMBLE_CONTRACT.json';assert not out.exists()
 plan=json.loads((r/'protocol/ROUND2_STABILITY_FREEZE.json').read_text());base=json.loads((r/'PROTOCOL_FREEZE.json').read_text())
 for rel,h in {**base['code_sha256'],**plan['additional_code_sha256']}.items():assert sha(r/rel)==h
 sys.path.insert(0,str(r/'src'));import stability_core_r2 as core
 table=pd.read_csv(r/'inputs/split_manifest.csv');train=table[table.side=='training']
 checked_weights=0
 for draw in base['draws']:
  dates=sorted(train[train.variant_id.isin(draw['training_ids'])].calendar_date.unique())
  seed=20261015+int(hashlib.sha256(draw['draw_id'].encode()).hexdigest()[:8],16)
  expected=np.random.default_rng(seed).exponential(1,size=(16,len(dates)));saved=plan['date_weight_map'][draw['draw_id']]
  assert seed==saved['seed'];assert np.array_equal(expected,np.array([[w[d] for d in dates] for w in saved['weights']]))
  for sp in plan['trials']:
   if sp['draw_id']==draw['draw_id'] and sp.get('bag'):
    assert sp['ensemble_weights']==saved['weights'] and all(set(w)==set(dates) for w in sp['ensemble_weights'])
    assert np.isfinite(expected).all() and (expected>0).all();checked_weights+=1
 assert checked_weights==36 and len(plan['trials'])==72
 # Transform/inference behavior with synthetic coefficients, not fitted models.
 rng=np.random.default_rng(722);tr=train[train.variant_id.isin(base['draws'][0]['training_ids'])]
 dates=tr.calendar_date.to_numpy();y=tr.label.to_numpy(int);x=rng.normal(size=(len(tr),7));test=rng.normal(100,3,size=(4,7))
 captured=[]
 def fake(dif,q,C,ratio,options):
  index=len(captured);captured.append({'dif':dif.copy(),'q':q.copy()})
  w=np.zeros(dif.shape[1]) if index==0 else np.arange(1,dif.shape[1]+1)/(index+1)
  return core.PairLinearEstimator(w[None,:],np.array([0])),{'numerically_eligible':True}
 core.solve_pair_differences=fake;cases=[]
 for method in plan['methods']:
  sp=next(t for t in plan['trials'] if t['method_id']==method['method_id']);captured.clear();hooks=[]
  b,details=core.train(x,y,dates,x*3,sp,lambda kind,n:hooks.append([kind,n]),12.9375)
  assert b['spec']==sp
  members=b.get('members',[b]);raw=(x-x.mean(0))/x.std(0)
  for i,member in enumerate(members):
   fit_columns=x[:,member['keep']]
   assert np.array_equal(member['mean'],fit_columns.mean(0)) and np.array_equal(member['scale'],fit_columns.std(0))
   expected=raw.copy()
   if sp.get('clip_z'):expected=np.clip(expected,-sp['clip_z'],sp['clip_z'])
   if sp.get('post')=='support_asinh':
    alpha=1-len(set(dates))/32;expected=np.arcsinh(alpha*expected)/alpha
   if sp.get('post')=='softclip8':expected=8*np.tanh(expected/8)
   assert np.allclose(core.transform(member,x),expected,rtol=0,atol=1e-12)
   q0,_=core.date_weights(y,dates)
   if sp.get('bag'):
    weight=sp['ensemble_weights'][i];multipliers=np.array([weight[d] for d in dates]);q0=q0*(multipliers[y==1,None]*multipliers[None,y==0]).ravel();q0/=q0.mean()
   assert np.array_equal(captured[i]['q'],q0)
  scores=core.predict(b,test);restored=pickle.loads(pickle.dumps(b));assert np.array_equal(scores,core.predict(restored,test))
  if sp.get('bag'):
   assert len(members)==16 and len(b['score_scales'])==16 and b['score_scales'][0]==1.
   expected_scores=[]
   for member,scale in zip(members,b['score_scales']):
    tscore=core.predict(member,x);expected_scale=float(tscore.std());expected_scale=expected_scale if expected_scale>=1e-12 else 1.
    assert scale==expected_scale;expected_scores.append(core.predict(member,test)/scale)
   assert np.array_equal(scores,np.mean(expected_scores,axis=0))
  cases.append({'method':sp['method_id'],'members_retained':len(members),'hooks_without_optimizer':len(hooks),'pickle_roundtrip':True,'constant_member_retained_with_scale1':bool(sp.get('bag'))})
 # Exact full-support identity, no optimization required.
 b=members[0].copy();b.update(post='support_asinh',post_alpha=0.,clip_z=None)
 assert np.array_equal(core.transform(b,test),(test-b['mean'])/b['scale'])
 result={'status':'passed','utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha(r/'protocol/ROUND2_STABILITY_FREEZE.json'),
  'frozen_ensemble_cells_checked':checked_weights,'shared_date_weight_seed_reproduction':True,'synthetic_cases':cases,
  'full_32_date_support_asinh_exact_identity':True,'evaluation_information_used_in_fitting':False,
  'actual_optimizer_calls':0,'actual_classifier_fits':0,'source_hashes':plan['additional_code_sha256'],'script_sha256':sha(__file__),
  'notes':['All ensemble constituents retained; no AP-based weighting/exclusion.',
           'Score SD is training-only; SD<1e-12 is fixed to1 including constant members.',
           'Frozen runner checks budget before each trial at +4, but ensemble can require32 calls; current exact1220 ceiling fits remaining1320, so no registered overrun. Any extension needs a prospective budget check.',
           'Predictions remain decision scores, not calibrated probabilities; date-weight draws are model perturbations, not independent validation.']}
 out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps({'status':'passed','ensemble_cells':checked_weights,'synthetic_cases':len(cases),'actual_fits':0}))
if __name__=='__main__':main()
