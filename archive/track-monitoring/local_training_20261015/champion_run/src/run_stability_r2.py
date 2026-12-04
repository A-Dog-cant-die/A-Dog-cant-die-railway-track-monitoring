"""Frozen resumable v12 runner, independent outputs, every actual fit ledgered."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
import argparse,pickle,traceback,warnings
from threadpoolctl import threadpool_limits
from common import *
from stability_core_r2 import transform
from stability_core_r2 import assemble,train,predict

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',required=True,type=Path);p.add_argument('--plan',default='PROTOCOL_FREEZE.json');p.add_argument('--pilot',action='store_true');a=p.parse_args();o=a.run_root.resolve()
    base=read(o/'PROTOCOL_FREEZE.json');plan=read(o/a.plan)
    for rel,h in base['code_sha256'].items():assert sha(o/rel)==h,rel
    for rel,v in read(o/'INPUT_SHA256.json').items():assert sha(o/rel)==v['sha256'],rel
    assert sha(o/'environment.json')==base['environment_sha256']
    for rel,h in plan.get('additional_code_sha256',{}).items():assert sha(o/rel)==h,rel
    s=pd.read_csv(o/'inputs/split_manifest.csv',float_precision='round_trip');tr0=s[s.side=='training'];ev=s[s.side=='evaluation'].sort_values('variant_id');mats={n:np.load(o/'inputs'/(n+'.npy')) for n in ['RAW','PCA_COMPONENT']}
    refs={(r['branch'],r['draw_id']):read(o/r['receipt']) for r in read(o/'reference/BASELINE_REGISTRY.json')}
    specs=plan['trials']
    if a.pilot:
        specs=[dict(next(sp for sp in specs if sp['trial_id']=='P00_PARALLEL_b100_r1'),trial_id='PILOT_BASELINE_FRESH',stage='pilot',force_fit=True)]
        specs += [sp for sp in plan['trials'] if sp['trial_id'] in ['P07_PARALLEL_b010_r3','P12_PARALLEL_b025_r1']]
    count=sum(1 for line in (o/'fit_ledger.jsonl').read_text().splitlines() if line.strip()) if (o/'fit_ledger.jsonl').exists() else 0
    for sp in specs:
        dest=o/'trials'/(sp['trial_id']+'.json')
        if dest.exists():
            rr=read(dest);assert rr['spec']==sp and rr['status'] in ['success','reused','failed']
            if rr['status'] in ['success','reused']:
                for k in ['prediction','model']:assert sha(o/rr[k+'_file'])==rr[k+'_sha256']
            continue
        elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(base['utc'])).total_seconds()
        if count+4>base['resource']['max_fit_calls'] or elapsed>base['resource']['wall_hours']*3600*(1-base['resource']['archive_reserve_fraction']):
            dump(o/'checkpoints'/('BUDGET_'+Path(a.plan).stem+'.json'),{'status':'incomplete_resource_limit','next_trial':sp['trial_id'],'fit_calls':count});return
        tr=tr0[tr0.variant_id.isin(sp['training_ids'])];assert signature(tr.variant_id)==signature(sp['training_ids'])
        xt=assemble(tr,mats,sp['branch']);xe=assemble(ev,mats,sp['branch']);xu=assemble(tr0,mats,sp['branch'])
        rr={'trial_id':sp['trial_id'],'spec':sp,'plan_file':a.plan,'plan_sha256':sha(o/a.plan),'code_identity':jhash(base['code_sha256']),
            'environment_sha256':sha(o/'environment.json'),'input_manifest_sha256':sha(o/'INPUT_SHA256.json'),
            'training_signature':signature(tr.variant_id),'training_records':len(tr),'training_positive':int(tr.label.sum()),
            'training_dates':tr.calendar_date.nunique(),'status':'started','fit_calls':0,'utc':now()};dump(dest,rr)
        # Mathematical identity only: same complete training scaler / same support factor1.
        reuse=not sp.get('force_fit') and (sp['method_id']=='P00_reference' or
          (sp['draw_id']=='b100_r1' and sp['method_id'] in ['P01_support_sqrt','P02_support_linear','P10_training112_unlabeled_scale','Q01_support_asinh']))
        if reuse:
            r=refs[(sp['branch'],sp['draw_id'])]
            for k in ['prediction','model']:assert sha(o/r[k+'_file'])==r[k+'_sha256']
            old=pd.read_csv(o/r['prediction_file'],float_precision='round_trip');assert old.variant_id.tolist()==ev.variant_id.tolist() and old.label.tolist()==ev.label.tolist()
            rr.update(save_prediction(o,sp,ev,old.score.to_numpy(),'decision_score_not_probability'))
            rr.update(status='reused',reused_from=r['source_trial'],reuse_basis='exact v11 fixed objective or full-population mathematical identity',model_file=r['model_file'],model_sha256=r['model_sha256'],numerically_eligible=True,seconds=0.)
            dump(dest,rr);continue
        def hook(kind,n):
            nonlocal count
            assert count<base['resource']['max_fit_calls']
            append(o/'fit_ledger.jsonl',{'utc':now(),'trial_id':sp['trial_id'],'kind':kind,'n':int(n),'training_signature':rr['training_signature']});count+=1;rr['fit_calls']+=1;dump(dest,rr)
        started=time.perf_counter()
        try:
            with threadpool_limits(limits=2),warnings.catch_warnings(record=True) as ww:
                b,details=train(xt,tr.label.to_numpy(int),tr.calendar_date.tolist(),xu,sp,hook,base['full_training_harmonic_date_support'])
                score=predict(b,xe);assert np.isfinite(score).all();rr.update(details)
                rr.update(save_prediction(o,sp,ev,score,'decision_score_not_probability'))
                mut=ev.copy();mut['calendar_date']='not_predictor';mut['label']=1-mut.label
                for name in ['stored_acc_samp','c1_sample_count','GPS_raw_point_count']:mut[name]=np.nan
                assert np.array_equal(assemble(mut,mats,sp['branch']),xe)
                mp=o/'models'/(sp['trial_id']+'.pkl')
                with mp.open('wb') as f:pickle.dump(b,f)
                with mp.open('rb') as f:bb=pickle.load(f)
                assert np.array_equal(predict(bb,xe),score)
                rr.update(status='success',model_file=mp.relative_to(o).as_posix(),model_sha256=sha(mp),warnings=[str(w.message) for w in ww],input_contract_invariance=True,model_reload_verified=True,
                          evaluation_max_abs_transformed=max(float(np.abs(__import__('stability_core_r2').transform(member,xe)).max()) for member in b.get('members',[b])))
                if sp['trial_id']=='PILOT_BASELINE_FRESH':
                    orig=pd.read_csv(o/refs[('PARALLEL','b100_r1')]['prediction_file'],float_precision='round_trip')
                    rr['v11_max_score_delta']=float(np.max(np.abs(orig.score-score)))
                    assert np.array_equal(orig.score.to_numpy(),score),'Baseline regression not bitwise equal'
        except Exception as e:rr.update(status='failed',error=repr(e),traceback=traceback.format_exc())
        rr.update(seconds=time.perf_counter()-started,ended_utc=now());dump(dest,rr);registry(o)
        print(json.dumps({'trial':sp['trial_id'],'status':rr['status'],'AP':rr.get('metrics',{}).get('pooled_AP'),'fits':count}),flush=True)
    registry(o);dump(o/'checkpoints'/(Path(a.plan).stem+('_pilot' if a.pilot else '')+'.json'),{'status':'complete','trials':len(specs),'fit_calls':count,'utc':now()})
if __name__=='__main__':main()
