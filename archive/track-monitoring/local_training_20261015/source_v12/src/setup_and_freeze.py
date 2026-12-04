"""Create isolated portable v12 inputs and freeze before first new score."""
import argparse,shutil,platform,sys,importlib.metadata
from pathlib import Path
import json,hashlib
from datetime import datetime,timezone
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    p=argparse.ArgumentParser();p.add_argument('--source-run',required=True,type=Path);p.add_argument('--run-root',required=True,type=Path);a=p.parse_args();src=a.source_run.resolve();o=a.run_root.resolve()
    assert not (o/'PROTOCOL_FREEZE.json').exists()
    for d in ['inputs','reference','protocol','predictions','models','trials','logs','reports','reflections','tables','audit']: (o/d).mkdir(parents=True,exist_ok=True)
    inputs={}
    def cp(rel,dest):
        f=o/dest;f.parent.mkdir(parents=True,exist_ok=True);assert not f.exists();shutil.copyfile(src/rel,f);assert sha(f)==sha(src/rel);inputs[dest]={'source_relative':rel,'sha256':sha(f)}
    for f in ['split_manifest.csv','original_draws.json']:cp('inputs/'+f,'inputs/'+f)
    for f in ['RAW','PCA_COMPONENT']:cp('features/matrices/'+f+'.npy','inputs/'+f+'.npy')
    for f in ['common.py','fast_pair_solver.py','ranking_core.py']:cp('src/'+f,'src/'+f)
    for f in ['FINAL_ACCEPTANCE.json','environment.json','protocol/FINAL_RELIABILITY_FREEZE.json']:cp(f,'reference/'+Path(f).name)
    oldplan=read(src/'protocol/FINAL_RELIABILITY_FREEZE.json');references=[]
    for l in oldplan['family_member_links']:
        if l['family_id'] not in ['FAM_31a3581d4725','FAM_beedf13b044e'] or l['representation']!='S':continue
        r=read(src/'trials'/(l['trial_id']+'.json'));name=l['trial_id']
        for kind in ['prediction','model']:
            dest='reference/'+kind+'s/'+name+Path(r[kind+'_file']).suffix;cp(r[kind+'_file'],dest);r[kind+'_file']=dest
        r['source_trial']=name;r['branch_v12']='PARALLEL' if l['family_id']=='FAM_31a3581d4725' else 'RAW'
        dump(o/'reference/trials'/(name+'.json'),r);references.append({'draw_id':l['draw_id'],'branch':r['branch_v12'],'receipt':'reference/trials/'+name+'.json'})
    dump(o/'reference/BASELINE_REGISTRY.json',references)
    import pandas as pd,numpy as np
    s=pd.read_csv(o/'inputs/split_manifest.csv',float_precision='round_trip');tr=s[s.side=='training'];ev=s[s.side=='evaluation']
    assert len(tr)==112 and tr.label.sum()==91 and len(ev)==251 and ev.label.sum()==160
    dr=read(o/'inputs/original_draws.json');draws=[d for d in dr if d['eligible'] and not d['alias_of']];assert len(draws)==9
    base={'C':.00225,'l1_ratio':.1,'date_blend':1.,'scaler_scope':'members','model':'pair_rank'}
    variants=[('P00_reference',{}),('P01_support_sqrt',{'support_power':.5}),('P02_support_linear',{'support_power':1.}),
      ('P03_half_date_weight',{'date_blend':.5}),('P04_record_pair_weight',{'date_blend':0.}),
      ('P05_clip8',{'clip_z':8.}),('P06_clip4',{'clip_z':4.}),('P07_asinh',{'asinh':True}),
      ('P08_shrinkage_LDA',{'model':'lda'}),('P09_date_centroids',{'date_centroids':True}),
      ('P10_training112_unlabeled_scale',{'scaler_scope':'training112_unlabeled'}),
      ('P11_training112_unlabeled_PCA90',{'scaler_scope':'training112_unlabeled','pca_variance':.9}),
      ('P12_datepair_DRO05',{'dro_tau':.5}),('P13_datepair_DRO1',{'dro_tau':1.})]
    methods=[dict(base,**v,method_id=k) for k,v in variants]
    # dict merge above written explicitly to avoid duplicate keyword overrides.
    methods=[{**base,**v,'method_id':k} for k,v in variants]
    specs=[]
    for m in methods:
      for branch in ['PARALLEL','RAW']:
       for d in draws:
        specs.append({**m,'branch':branch,'draw_id':d['draw_id'],'training_ids':d['training_ids'],
          'trial_id':m['method_id'].split('_')[0]+'_'+branch+'_'+d['draw_id'],'stage':'round1'})
    env={'python':sys.version,'platform':platform.platform(),'executable_role':'existing isolated search environment','packages':{k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','scikit-learn','threadpoolctl']},'threads':2}
    dump(o/'environment.json',env);dump(o/'INPUT_SHA256.json',inputs)
    code={f.relative_to(o).as_posix():sha(f) for f in (o/'src').glob('*.py') if f.name not in ['audit_v11_baseline.py']}
    full=tr.groupby('calendar_date').label.first();support=2/(1/int(full.sum())+1/int((full==0).sum()))
    protocol={'utc':datetime.now(timezone.utc).isoformat(),'version':'v12','task':'unchanged full-record observed tamping calendar association +/-60days',
      'development_only':True,'fixed_population':[112,91,251,160,56,36],'primary_metric':'record pooled AP over all251',
      'additional_metrics':['ROC_AUC','date_equal_weight_AP','date_decision_AP','top26_negative_weight'],
      'pure_signal_only':True,'forbidden_predictors':['metadata M','stored_acc_samp and explicit reconstruction','dates/events/filename/label-derived information'],
      'allowed_dates':'training loss grouping only; evaluation dates diagnostics/auxiliary metrics only',
      'source_v11_zip_sha256':'60720f8a39c41654e69d1a3d5c8b598067ecd6f59ca6735e16bdbfa0bd82b10a',
      'full_training_harmonic_date_support':support,'draws':draws,'original_draws_disposition':'unchanged9 eligible unique; one singleclass and two aliases no additional draws',
      'round1_methods':methods,'trials':specs,'code_sha256':code,'input_manifest_sha256':sha(o/'INPUT_SHA256.json'),'environment_sha256':sha(o/'environment.json'),
      'resource':{'max_fit_calls':1800,'wall_hours':4,'archive_reserve_fraction':.2},
      'pilot':['P00_PARALLEL_b100_r1_fresh','P07_PARALLEL_b010_r3','P12_PARALLEL_b025_r1'],
      'unlabeled_information':'P10/P11 use all112 training-side feature records without unbudgeted labels; separate information contract, no2015 fitting',
      'comparison_rules':'every method all9 same members and251 same eval; pair RAW/PARALLEL; no resampling of failed/singleclass; no date-specific correction',
      'stability_rule':'report all9; primary stability summary min/median of8 partial-budget AP and improve/worsen counts against matched v11; full budget separately; no independent CI',
      'round2_policy':'At most4 complementary configurations/combinations selected after full round1 reflection, then all9 and both inputs. A fixed16-member training-date exponential-weight ensemble may be evaluated with seed20261015, no2015 weight fit. Selection based on stated developmental full/low-budget tradeoff, never cherry-pick draws.',
      'stopping':'complete two registered mechanism rounds and final reproduction; no unbounded search to1; failure retained; true confirmation only eligible new data'}
    dump(o/'PROTOCOL_FREEZE.json',protocol)
    dump(o/'LOCAL_PATHS.private.json',{'project_root':str(o.parent),'source_run':str(src),'output_root':str(o),'python_environment':sys.executable})
    print(json.dumps({'trials':len(specs),'methods':len(methods),'draws':len(draws),'full_support':support}))
if __name__=='__main__':main()
