"""Read-only final portable-run and unlabeled-regional-score verification."""
import argparse,collections,json,pickle,shutil
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from audit_v11_baseline import sha,metrics
from audit_stability_trials import transform
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def main():
 p=argparse.ArgumentParser();p.add_argument('--run-root',required=True,type=Path);p.add_argument('--peer-root',required=True,type=Path);p.add_argument('--v11-root',required=True,type=Path);a=p.parse_args();r=a.run_root.resolve();peer=a.peer_root.resolve();old=a.v11_root.resolve();audit=r/'audit';proof=audit/'portable_reproduction';assert not proof.exists() or not any(proof.iterdir());proof.mkdir(exist_ok=True)
 now=datetime.now(timezone.utc).isoformat();receipt=read(peer/'REPRODUCTION_RECEIPT.json');ledger=[json.loads(x) for x in (peer/'fit_ledger.jsonl').read_text().splitlines() if x.strip()]
 assert len(ledger)==4 and receipt['actual_fit_calls']==4
 source_checked={}
 for rel,h in receipt['source_files_sha256'].items():
  assert sha(r/rel)==h and sha(peer/rel)==h,(rel,'source_snapshot');source_checked[rel]=h
 repaired=read(peer/'PROTOCOL_FREEZE.json');original=read(peer/'RESOURCE_REPAIR_ORIGINAL_PROTOCOL.json');assert original['resource']['max_fit_calls']==4 and repaired['resource']['max_fit_calls']==6
 normalized=json.loads(json.dumps(repaired));normalized['resource']['max_fit_calls']=4
 normalized['utc']=original['utc'];normalized['purpose']=original['purpose']
 assert normalized==original
 independent=read(peer/'audit/PORTABLE_ENTRY_TRIALS_INDEPENDENT_AUDIT.json');assert independent['status']=='passed' and independent['scope_fit_calls']==4
 results=[]
 for comp in receipt['comparisons']:
  q=read(peer/'trials'/f"{comp['trial']}.json");src=read(r/'trials'/f"{comp['source_trial']}.json")
  pred=pd.read_csv(peer/q['prediction_file'],float_precision='round_trip');reference=pd.read_csv(r/src['prediction_file'],float_precision='round_trip')
  assert pred.variant_id.tolist()==reference.variant_id.tolist() and pred.label.tolist()==reference.label.tolist()
  assert np.array_equal(pred.score.to_numpy(),reference.score.to_numpy())
  met=metrics(pred)
  for key,value in met.items():assert np.isclose(value,comp['metrics'][key],rtol=0,atol=1e-12)
  assert sha(peer/q['prediction_file'])==q['prediction_sha256']==comp['prediction_sha256']
  results.append(dict(trial_id=comp['trial'],source_trial=comp['source_trial'],scores_bitwise_equal=True,max_score_delta=0.,metrics=met))
 assert len(results)==2
 # Copy only compact proof files, never data/cache matrices.
 paths=['REPRODUCTION_RECEIPT.json','RESOURCE_REPAIR_ORIGINAL_PROTOCOL.json','PROTOCOL_FREEZE.json','protocol/FINAL_REPRODUCTION_FREEZE.json','fit_ledger.jsonl','trial_registry.csv','logs/run.log','logs/run_v2.log','audit/PORTABLE_ENTRY_TRIALS_INDEPENDENT_AUDIT.json','audit/PORTABLE_ENTRY_TRIALS_INDEPENDENT_READBACK.csv']
 for folder in ['trials','predictions','models']:paths.extend(p.relative_to(peer).as_posix() for p in (peer/folder).glob('*') if p.is_file())
 copies={}
 for rel in paths:
  dst=proof/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(peer/rel,dst);assert sha(dst)==sha(peer/rel);copies[rel]=sha(dst)
 write(proof/'COPY_SHA256.json',copies)
 write(proof/'PORTABLE_REPRODUCTION_INDEPENDENT.json',dict(status='passed',utc=now,source_snapshot_files=len(source_checked),source_snapshot_sha256=source_checked,
  population=[251,160,56,36],actual_fit_calls=4,classifier_fits=2,preprocessor_fits=2,comparisons=results,
  resource_gate_repair='Changed max_fit_calls4->6 plus receipt UTC/purpose description; scientific configuration unchanged. First completed model retained, second then executed; actual4 calls. Failure and two logs preserved.',no_search_or_confirmation=True,independent_model_audit_sha256=sha(proof/'audit/PORTABLE_ENTRY_TRIALS_INDEPENDENT_AUDIT.json'),copy_manifest_sha256=sha(proof/'COPY_SHA256.json'),script_sha256=sha(__file__)))
 original_account=read(audit/'FINAL_FIT_ACCOUNTING.json');assert original_account['total_fit_calls']==1704
 write(audit/'FINAL_FIT_ACCOUNTING_v2.json',dict(status='passed',utc=now,main_fit_accounting_sha256=sha(audit/'FINAL_FIT_ACCOUNTING.json'),main_trial_receipts=329,main_fit_calls=1704,
  portable_reproduction_trial_receipts=2,portable_reproduction_fit_calls=4,total_trial_receipts_across_scopes=331,total_actual_fit_calls_across_scopes=1708,
  main_fit_kinds=original_account['fit_kinds'],portable_fit_kinds=dict(collections.Counter(x['kind'] for x in ledger)),
  generalization_new_model_fit_calls=0,independent_confirmation_fit_calls=0,audit_model_fit_calls=0,main_budget_limit=1800,main_budget_passed=True,
  scope_note='Trial identifiers repeat across independent run directories; scopes are counted separately. Original main1704 accounting remains unchanged.',portable_audit_sha256=sha(proof/'PORTABLE_REPRODUCTION_INDEPENDENT.json'),script_sha256=sha(__file__)))
 # Sealed, label-free region diagnostics; evaluate existing models, not fit.
 gen=r/'generalization';seal=read(gen/'GENERALIZATION_SEAL_V12.json');manifest=pd.read_csv(gen/'OUTPUT_SHA256_FINAL.csv')
 assert sha(gen/'OUTPUT_SHA256_FINAL.csv')==seal['manifest_sha256'] and len(manifest)==seal['files']==93
 assert manifest.bytes.sum()==seal['bytes']
 for row in manifest.itertuples():assert (gen/row.path).stat().st_size==row.bytes and sha(gen/row.path)==row.sha256,row.path
 protocol=read(gen/'final_candidates/PROTOCOL_FREEZE.json')
 for rel,h in protocol['input_sha256'].items():assert sha(r/rel)==h,rel
 scores=pd.read_csv(gen/'final_candidates/ALL_MODEL_SCORES.csv',float_precision='round_trip');idx=pd.read_csv(gen/'regional_stress/RECORD_INDEX.csv',float_precision='round_trip')
 assert len(scores)==432 and not scores.duplicated(['model','condition','variant_id']).any() and 'label' not in scores.columns
 assert len(idx)==12 and idx.variant_id.is_unique
 source=pd.read_csv(r/'inputs/split_manifest.csv',float_precision='round_trip');train=source[source.side=='training'];ix=train.matrix_row_index.to_numpy(int)
 xtrain=np.c_[np.load(r/'inputs/RAW.npy')[ix].astype(float),np.load(r/'inputs/PCA_COMPONENT.npy')[ix].astype(float)]
 modelpaths={'v11_CR136_051':old/'models/CR136_051.pkl'}
 for tid in protocol['models']:modelpaths[tid]=r/read(r/'trials'/f'{tid}.json')['model_file']
 model_checks=[];max_error=0.
 with threadpool_limits(limits=2):
  for name,path in modelpaths.items():
   with path.open('rb') as f:b=pickle.load(f)
   w=b['estimator'].coef_.ravel();train_score=transform(b,xtrain)@w;scale=float(train_score.std());assert scale>0
   original_score=None
   for condition in protocol['conditions']:
    features=np.load(gen/'regional_stress/features'/f'{condition}.npy');assert features.shape==(12,272)
    prediction=transform(b,features)@w
    block=scores[(scores.model==name)&(scores.condition==condition)].set_index('variant_id').loc[idx.variant_id]
    delta=float(np.max(np.abs(prediction-block.score.to_numpy())));assert delta<=1e-12,(name,condition,delta);max_error=max(max_error,delta)
    assert np.allclose(block.own_training_score_sd,scale,rtol=0,atol=1e-12)
    assert np.allclose(block.score_div_training_SD,prediction/scale,rtol=0,atol=1e-12)
    if condition=='original':original_score=prediction
    assert original_score is not None
    assert np.allclose(block.original_score,original_score,rtol=0,atol=1e-12)
    assert np.allclose(block.score_change,prediction-original_score,rtol=0,atol=1e-12)
    assert np.allclose(block.abs_score_change_train_sd,np.abs(prediction-original_score)/scale,rtol=0,atol=1e-12)
    model_checks.append(dict(model=name,condition=condition,records=12,model_sha256=sha(path),feature_sha256=sha(gen/'regional_stress/features'/f'{condition}.npy'),score_max_delta=delta,training_score_sd=scale))
 assert len(model_checks)==36 and seal['total_model_score_rows']==432
 write(audit/'GENERALIZATION_INDEPENDENT_AUDIT.json',dict(status='passed',utc=now,sealed_files_verified=93,sealed_bytes=seal['bytes'],seal_sha256=sha(gen/'GENERALIZATION_SEAL_V12.json'),manifest_sha256=seal['manifest_sha256'],input_sha256_verified=protocol['input_sha256'],rows_recomputed=432,source_records=12,conditions=12,models=3,prediction_max_delta=max_error,all_score_checks=model_checks,
  raw_waveforms_reopened_by_this_audit=False,new_fit_calls=0,AP_computed=False,labels_used=False,scope='Unlabeled perturbation and distribution diagnostics only, not Region5 confirmation or cross-region task AP.',script_sha256=sha(__file__)))
 print(json.dumps(dict(status='passed',portable_fits=4,total_fits_all_scopes=1708,generalization_rows_recomputed=432,generalization_max_delta=max_error)))
if __name__=='__main__':main()
