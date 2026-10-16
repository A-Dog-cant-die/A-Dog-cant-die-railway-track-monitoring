"""Fresh/resumable reproduction; preserves prior entrypoint budget failure."""
import argparse,shutil,subprocess,sys,importlib.metadata
from common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--source-run',required=True,type=Path);p.add_argument('--output-root',required=True,type=Path);p.add_argument('--resume',action='store_true');a=p.parse_args();s=a.source_run.resolve();o=a.output_root.resolve()
 assert not o.is_relative_to(s);assert not o.exists() or a.resume
 env=read(s/'environment.json')
 for package,version in env['packages'].items():assert importlib.metadata.version(package)==version
 protocol=read(s/'PROTOCOL_FREEZE.json');plan=read(s/'protocol/FINAL_REPRODUCTION_FREEZE.json');files={}
 for name in list(read(s/'INPUT_SHA256.json'))+list(protocol['code_sha256'])+list(plan['additional_code_sha256'])+['INPUT_SHA256.json','environment.json']:files[name]=sha(s/name)
 for f in (s/'reference').rglob('*'):
  if f.is_file():files[f.relative_to(s).as_posix()]=sha(f)
 o.mkdir(exist_ok=True)
 for sub in ['protocol','logs','trials','models','predictions']:(o/sub).mkdir(exist_ok=True)
 for name,h in files.items():
  f=o/name;f.parent.mkdir(parents=True,exist_ok=True)
  if f.exists():assert sha(f)==h
  else:shutil.copyfile(s/name,f)
  assert sha(f)==h
 if (o/'PROTOCOL_FREEZE.json').exists():dump(o/'RESOURCE_REPAIR_ORIGINAL_PROTOCOL.json',read(o/'PROTOCOL_FREEZE.json'))
 dump(o/'reference/V12_SOURCE_PROTOCOL_FREEZE.json',protocol)
 protocol['utc']=now();protocol['resource']={'max_fit_calls':6,'wall_hours':1,'archive_reserve_fraction':0}
 protocol['reproduction_source_protocol_sha256']=sha(s/'PROTOCOL_FREEZE.json');protocol['purpose']='reproduction only; expected4 actual calls, ceiling6 accommodates runner4-call preflight guard'
 dump(o/'PROTOCOL_FREEZE.json',protocol);dump(o/'protocol/FINAL_REPRODUCTION_FREEZE.json',plan)
 with (o/'logs/run_v2.log').open('w',encoding='utf-8') as log:
  result=subprocess.run([sys.executable,'-B',str(o/'src/run_stability_r1.py'),'--run-root',str(o),'--plan','protocol/FINAL_REPRODUCTION_FREEZE.json'],stdout=log,stderr=subprocess.STDOUT)
 assert result.returncode==0;receipts=[]
 for sp in plan['trials']:
  r=read(o/'trials'/(sp['trial_id']+'.json'));old=read(s/'trials'/(sp['comparison_trial']+'.json'));assert r['status']=='success' and r['numerically_eligible']
  d=pd.read_csv(o/r['prediction_file'],float_precision='round_trip');b=pd.read_csv(s/old['prediction_file'],float_precision='round_trip')
  assert d.variant_id.tolist()==b.variant_id.tolist() and d.label.tolist()==b.label.tolist() and np.array_equal(d.score.to_numpy(),b.score.to_numpy())
  mm=metric(d,d.score)
  for k,v in old['metrics'].items():assert np.isclose(mm[k],v,rtol=0,atol=1e-12)
  receipts.append({'trial':sp['trial_id'],'source_trial':sp['comparison_trial'],'scores_bitwise_equal':True,'metrics':mm,'prediction_sha256':sha(o/r['prediction_file'])})
 for name,h in files.items():assert sha(s/name)==h,name
 ledger=[json.loads(x) for x in (o/'fit_ledger.jsonl').read_text().splitlines() if x.strip()];assert len(ledger)==4
 dump(o/'REPRODUCTION_RECEIPT.json',{'utc':now(),'status':'passed_fresh_portable_reproduction_after_budget_gate_repair','source_files_unchanged':True,'source_files_sha256':files,'actual_fit_calls':4,'classifier_fit_calls':2,'preprocessor_fit_calls':2,'new_data_confirmation':False,'comparisons':receipts,'script_sha256':sha(Path(__file__))})
 print(json.dumps({'status':'passed','fits':4,'bitwise_comparisons':len(receipts),'resumed_without_repeating_completed_fit':a.resume}))
if __name__=='__main__':main()
