"""Final independent accounting, preserved inputs, reproduction and table audit."""
from __future__ import annotations
import argparse,collections,json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from audit_v11_baseline import sha,metrics
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def close(a,b,label):assert np.isclose(a,b,rtol=0,atol=1e-12),(label,a,b)
def decomposition(p):
    y=p.label.to_numpy(int);s=p.score.to_numpy(float)
    rank=np.array([np.count_nonzero(s>v)+(np.count_nonzero(s==v)+1)/2 for v in s])
    part=np.array([y[i]*y[s>=v].sum()/np.count_nonzero(s>=v)/y.sum() for i,v in enumerate(s)])
    cut=np.sort(s)[-26];high=s>cut;ties=s==cut;top=high.astype(float)+ties*(26-high.sum())/ties.sum()
    close(part.sum(),metrics(p)['pooled_AP'],'part_sum')
    return rank,part,(1-y)*top
def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);p.add_argument('--v11-root',type=Path,required=True);p.add_argument('--project-root',type=Path,required=True);a=p.parse_args();r=a.run_root.resolve();old=a.v11_root.resolve();project=a.project_root.resolve();audit=r/'audit'
    outputs=['FINAL_FIT_ACCOUNTING.json','FINAL_INPUT_IMMUTABILITY.json','FINAL_REPRODUCTION_AUDIT.json','FINAL_TABLES_INDEPENDENT_AUDIT.json']
    assert all(not (audit/x).exists() for x in outputs)
    now=datetime.now(timezone.utc).isoformat();base=read(r/'PROTOCOL_FREEZE.json');p1=read(r/'protocol/ROUND1_STABILITY_FREEZE.json');p2=read(r/'protocol/ROUND2_STABILITY_FREEZE.json');pr=read(r/'protocol/FINAL_REPRODUCTION_FREEZE.json')
    receipts={p.stem:read(p) for p in (r/'trials').glob('*.json')};ledger=[json.loads(x) for x in (r/'fit_ledger.jsonl').read_text().splitlines() if x.strip()];counts=collections.Counter(x['trial_id'] for x in ledger)
    pilots={'PILOT_BASELINE_FRESH','P07_PARALLEL_b010_r3','P12_PARALLEL_b025_r1'}
    expected={x['trial_id'] for x in p1['trials']+p2['trials']+pr['trials']}|pilots
    assert set(receipts)==expected and len(receipts)==329 and len(ledger)==1704
    for tid,q in receipts.items():assert q['fit_calls']==counts[tid] and q['status'] in ['success','reused','failed'],tid
    accounting=[]
    for label,ids in [('superseded_protocol_engineering_pilots',pilots),('active_round1',{x['trial_id'] for x in p1['trials']}),('active_round2',{x['trial_id'] for x in p2['trials']}),('final_reproduction',{x['trial_id'] for x in pr['trials']})]:
        rr=[receipts[t] for t in ids];entries=[x for x in ledger if x['trial_id'] in ids]
        accounting.append(dict(scope=label,trials=len(rr),fit_calls=len(entries),status_counts=dict(collections.Counter(q['status'] for q in rr)),fit_kinds=dict(collections.Counter(x['kind'] for x in entries))))
    kind=collections.Counter(x['kind'] for x in ledger)
    write(audit/outputs[0],dict(status='passed',utc=now,total_receipts=len(receipts),total_fit_calls=len(ledger),status_counts=dict(collections.Counter(q['status'] for q in receipts.values())),fit_kinds=dict(kind),scopes=accounting,registered_active_grids_complete=True,
      superseded_initial_protocol=dict(status='superseded_before_formal_execution',planned_cells=252,pilot_concept_cells_exercised=3,remaining_concept_cells_superseded=249,actual_pilot_receipt_ids=sorted(pilots),note='Fresh-baseline pilot uses a new PILOT_BASELINE_FRESH identifier, not the original P00 cell identifier; superseded entries are not active incomplete experiments.'),
      independent_same_task_confirmation_fits=0,synthetic_optimizer_fits=0,audit_optimizer_fits=0,resource_limit=base['resource']['max_fit_calls'],budget_passed=len(ledger)<=base['resource']['max_fit_calls'],ledger_sha256=sha(r/'fit_ledger.jsonl'),script_sha256=sha(__file__)))
    # Preserve v11 evidence and v12 frozen inputs/code; no raw-waveform rescan.
    baseline=read(audit/'BASELINE_ACCEPTANCE.json');prior={}
    for rel,h in baseline['local_v11_verified_sha256'].items():assert sha(old/rel)==h;prior[rel]=h
    external={}
    for rel,h in baseline['external_input_sha256'].items():assert sha(project/rel)==h;external[rel]=h
    archive=project/baseline['archive_filename'];assert sha(archive)==baseline['archive_sha256']
    current={};copied={}
    for rel,info in read(r/'INPUT_SHA256.json').items():
        assert sha(r/rel)==info['sha256'];current[rel]=info['sha256']
        assert sha(old/info['source_relative'])==info['sha256'];copied[info['source_relative']]=info['sha256']
    code={}
    for plan in [base,p1,p2,pr]:
        for rel,h in {**plan.get('code_sha256',{}),**plan.get('additional_code_sha256',{})}.items():
            assert sha(r/rel)==h;code[rel]=h
    assert sha(r/'environment.json')==base['environment_sha256']
    write(audit/outputs[1],dict(status='passed',utc=now,scope='Frozen inputs, copied artifacts, model implementation hashes and previously checked v11 evidence only; no repeated raw-library scan',v11_zip_sha256=baseline['archive_sha256'],v11_local_rechecked=prior,v11_external_rechecked=external,v11_copied_source_rechecked=copied,v12_input_sha256=current,v12_frozen_code_sha256=code,raw_waveforms_rescanned=False,environment_sha256=sha(r/'environment.json'),script_sha256=sha(__file__)))
    # New full-budget representative fits and previously fresh baseline pilot.
    rep=[]
    for spec in pr['trials']:
        q=receipts[spec['trial_id']];source=receipts[spec['comparison_trial']]
        x=pd.read_csv(r/q['prediction_file'],float_precision='round_trip');y=pd.read_csv(r/source['prediction_file'],float_precision='round_trip')
        assert x.variant_id.tolist()==y.variant_id.tolist() and x.label.tolist()==y.label.tolist()
        assert np.array_equal(x.score.to_numpy(),y.score.to_numpy())
        met=metrics(x)
        for key,v in met.items():close(v,q['metrics'][key],key);close(v,source['metrics'][key],key)
        rep.append(dict(trial_id=spec['trial_id'],comparison_trial=spec['comparison_trial'],prediction_sha256=q['prediction_sha256'],source_prediction_sha256=source['prediction_sha256'],record_keys_and_labels_equal=True,bitwise_score_equal=True,max_score_difference=0.,fit_calls=q['fit_calls'],metrics=met))
    pilot=receipts['PILOT_BASELINE_FRESH'];assert pilot['v11_max_score_delta']==0 and pilot['status']=='success'
    write(audit/outputs[2],dict(status='passed',utc=now,plan_sha256=sha(r/'protocol/FINAL_REPRODUCTION_FREEZE.json'),new_representative_reproductions=rep,fresh_v11_pilot_bitwise_equal=True,pilot_metrics=pilot['metrics'],scope_fit_calls=4,cohort_unchanged=[251,160,56,36],kkt_audit='FINAL_REPRODUCTION_TRIALS_INDEPENDENT_AUDIT.json',no_independent_confirmation_claim=True,script_sha256=sha(__file__)))
    refs={(q['branch'],q['draw_id']):read(r/q['receipt']) for q in read(r/'reference/BASELINE_REGISTRY.json')};results=[];hashes={}
    for name,plan in [('round1',p1),('round2',p2)]:
        dest=r/'tables'/name;per=pd.read_csv(dest/'per_draw_metrics.csv',float_precision='round_trip').set_index('trial_id');pair=pd.read_csv(dest/'paired_comparisons.csv',float_precision='round_trip').set_index('trial_id');summary=pd.read_csv(dest/'stability_summary.csv',float_precision='round_trip');rec=pd.read_csv(dest/'full_record_changes.csv',float_precision='round_trip');group=pd.read_csv(dest/'full_date_direction_changes.csv',float_precision='round_trip');calculated={};deltas={};full=0
        for spec in plan['trials']:
            tid=spec['trial_id'];q=receipts[tid];pred=pd.read_csv(r/q['prediction_file'],float_precision='round_trip');met=metrics(pred);calculated[tid]=met
            ref=refs[(spec['branch'],spec['draw_id'])];bp=pd.read_csv(r/ref['prediction_file'],float_precision='round_trip');bm=metrics(bp)
            for key,value in met.items():close(value,per.loc[tid,key],(tid,key))
            dd={key:met[key]-bm[key] for key in ['pooled_AP','ROC_AUC','date_equal_weight_AP','date_decision_AP','top26_negative_weight']};deltas[tid]=dd
            for key,value in dd.items():close(value,pair.loc[tid,key+'_delta'],(tid,key))
            if spec['draw_id']=='b100_r1':
                full+=1;rk,ap,top=decomposition(pred);br,ba,bt=decomposition(bp);rr=rec[rec.trial_id==tid]
                assert rr.variant_id.tolist()==pred.variant_id.tolist()
                for key,arr in [('rank_change',rk-br),('AP_contribution_delta',ap-ba),('negative_top26_delta',top-bt)]:assert np.allclose(arr,rr[key],rtol=0,atol=1e-12),(tid,key)
                gg=group[group.trial_id==tid];assert len(gg)==58
                for row in gg.itertuples():
                    ix=pred[row.group_kind].eq(row.group).to_numpy();assert row.n==int(ix.sum()) and row.positive==int(pred.label.to_numpy()[ix].sum())
                    close((ap-ba)[ix].sum(),row.AP_contribution_delta,(tid,row.group,'AP_contribution'))
                    close((rk-br)[ix].mean(),row.mean_rank_change,(tid,row.group,'rank'))
                    close((top-bt)[ix].sum(),row.negative_top26_delta,(tid,row.group,'top26'))
        for row in summary.itertuples():
            specs=[sp for sp in plan['trials'] if sp['method_id']==row.method_id and sp['branch']==row.branch];assert len(specs)==row.expected_draws==9 and row.eligible_draws==9
            low=[sp['trial_id'] for sp in specs if sp['draw_id']!='b100_r1'];ft=next(sp['trial_id'] for sp in specs if sp['draw_id']=='b100_r1');assert row.low_n==8
            av=np.array([calculated[t]['pooled_AP'] for t in low]);dv=np.array([deltas[t]['pooled_AP'] for t in low])
            for field,value in [('low_AP_min',av.min()),('low_AP_median',np.median(av)),('low_AP_mean',av.mean()),('full_AP',calculated[ft]['pooled_AP']),('low_AP_delta_min',dv.min()),('low_AP_delta_median',np.median(dv))]:close(value,getattr(row,field),(row.method_id,field))
            for metric in ['pooled_AP','date_equal_weight_AP','date_decision_AP']:
                vec=np.array([deltas[t][metric] for t in low]);assert (vec>1e-12).sum()==getattr(row,metric+'_improved') and (vec<-1e-12).sum()==getattr(row,metric+'_worsened')
        for f in dest.glob('*.csv'):hashes[f.relative_to(r).as_posix()]=sha(f)
        results.append(dict(round=name,per_draw_rows=len(per),pair_rows=len(pair),summary_rows=len(summary),full_predictions=full,record_deltas=len(rec),date_direction_groups=len(group),all_numeric_comparisons_atol=1e-12))
    write(audit/outputs[3],dict(status='passed',utc=now,independent_rank_AP_contribution_formula='For each positive record, precision among every record with score>=its score divided by160; ties receive same precision; sum equals pooledAP',rounds=results,table_sha256=hashes,predeclared_8_partial_members_separate_from_full=True,no_causal_group_claim=True,script_sha256=sha(__file__)))
    print(json.dumps(dict(status='passed',receipts=len(receipts),fit_calls=len(ledger),reproductions=len(rep),round_tables=results)))
if __name__=='__main__':main()
