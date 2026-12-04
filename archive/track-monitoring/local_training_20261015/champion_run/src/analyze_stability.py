"""Read every saved prediction; fixed-population paired summaries and harms."""
import argparse
from common import *

def ranks_parts(d):
    score=d.score.to_numpy();y=d.label.to_numpy();r=pd.Series(score).rank(ascending=False,method='average').to_numpy()
    z=pd.DataFrame({'s':score,'y':y}).groupby('s').agg(n=('y','size'),p=('y','sum')).sort_index(ascending=False)
    precision=z.p.cumsum()/z.n.cumsum();parts=y*np.array([precision[v] for v in score])/y.sum()
    cut=np.sort(score)[-26];hi=score>cut;tie=score==cut;top=hi.astype(float)+tie*(26-hi.sum())/tie.sum()
    return r,parts,top

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',required=True,type=Path);p.add_argument('--plan',required=True);p.add_argument('--output',required=True);a=p.parse_args();o=a.run_root.resolve();dest=o/a.output;assert not dest.exists();dest.mkdir(parents=True)
    plan=read(o/a.plan);cohort=pd.read_csv(o/'inputs/split_manifest.csv',float_precision='round_trip');ev=cohort[cohort.side=='evaluation'].sort_values('variant_id')
    refs={(r['branch'],r['draw_id']):read(o/r['receipt']) for r in read(o/'reference/BASELINE_REGISTRY.json')}
    rows=[];pairs=[];groups=[];records=[];outcomes=[]
    for sp in plan['trials']:
        r=read(o/'trials'/(sp['trial_id']+'.json'));assert r['spec']==sp
        assert r['status'] in ['success','failed','reused'],sp['trial_id']
        row={k:sp.get(k) for k in ['trial_id','method_id','branch','draw_id','scaler_scope','model','C','l1_ratio','clip_z','support_power','dro_tau']}
        row.update(status=r['status'],numerically_eligible=r.get('numerically_eligible',False),fit_calls=r['fit_calls'],seconds=r.get('seconds'),error=r.get('error',''))
        if r['status'] in ['success','reused']:
            assert sha(o/r['prediction_file'])==r['prediction_sha256'];assert sha(o/r['model_file'])==r['model_sha256']
            d=pd.read_csv(o/r['prediction_file'],float_precision='round_trip');assert d.variant_id.tolist()==ev.variant_id.tolist() and d.label.tolist()==ev.label.tolist()
            m=metric(d,d.score)
            for k,v in r['metrics'].items():assert np.isclose(m[k],v,atol=1e-12,rtol=0), (sp['trial_id'],k)
            row.update(m);ref=refs[(sp['branch'],sp['draw_id'])];b=pd.read_csv(o/ref['prediction_file'],float_precision='round_trip');bm=metric(b,b.score)
            pairs.append({**{k:row[k] for k in ['trial_id','method_id','branch','draw_id','numerically_eligible']},'baseline':ref['source_trial'],**{k+'_delta':m[k]-bm[k] for k in ['pooled_AP','ROC_AUC','date_equal_weight_AP','date_decision_AP','top26_negative_weight']}})
            if sp['draw_id']=='b100_r1':
                rank,part,top=ranks_parts(d);br,bp,bt=ranks_parts(b)
                assert abs(part.sum()-m['pooled_AP'])<1e-12
                changes=d[['variant_id','calendar_date','direction','label']].copy();changes['trial_id']=sp['trial_id'];changes['baseline']=ref['source_trial'];changes['rank_change']=rank-br;changes['AP_contribution_delta']=part-bp;changes['negative_top26_delta']=(1-d.label)*(top-bt)
                records.extend(changes.to_dict('records'))
                for kind in ['calendar_date','direction']:
                    for name,g in changes.groupby(kind):groups.append({'trial_id':sp['trial_id'],'method_id':sp['method_id'],'branch':sp['branch'],'baseline':ref['source_trial'],'group_kind':kind,'group':name,'n':len(g),'positive':int(g.label.sum()),'AP_contribution_delta':float(g.AP_contribution_delta.sum()),'mean_rank_change':float(g.rank_change.mean()),'negative_top26_delta':float(g.negative_top26_delta.sum())})
        rows.append(row)
    df=pd.DataFrame(rows);pf=pd.DataFrame(pairs)
    for (method,branch),g in df.groupby(['method_id','branch']):
        eligible=g[g.numerically_eligible & g.status.isin(['success','reused'])];low=eligible[eligible.draw_id!='b100_r1'];full=eligible[eligible.draw_id=='b100_r1'];p0=pf[(pf.method_id==method)&(pf.branch==branch)&(pf.draw_id!='b100_r1')&pf.numerically_eligible]
        outcomes.append({'method_id':method,'branch':branch,'scaler_scope':g.scaler_scope.iloc[0],'expected_draws':len(g),'eligible_draws':len(eligible),'low_n':len(low),'low_AP_min':float(low.pooled_AP.min()) if len(low) else None,'low_AP_median':float(low.pooled_AP.median()) if len(low) else None,'low_AP_mean':float(low.pooled_AP.mean()) if len(low) else None,'full_AP':float(full.pooled_AP.iloc[0]) if len(full) else None,
            **{k+'_improved':int((p0[k+'_delta']>1e-12).sum()) for k in ['pooled_AP','date_equal_weight_AP','date_decision_AP']},
            **{k+'_worsened':int((p0[k+'_delta']<-1e-12).sum()) for k in ['pooled_AP','date_equal_weight_AP','date_decision_AP']},
            'low_AP_delta_min':float(p0.pooled_AP_delta.min()) if len(p0) else None,'low_AP_delta_median':float(p0.pooled_AP_delta.median()) if len(p0) else None})
    for name,data in [('per_draw_metrics',df),('paired_comparisons',pf),('stability_summary',pd.DataFrame(outcomes)),('full_date_direction_changes',pd.DataFrame(groups)),('full_record_changes',pd.DataFrame(records))]:data.to_csv(dest/(name+'.csv'),index=False,float_format='%.17g')
    dump(dest/'READBACK_RECEIPT.json',{'utc':now(),'plan':a.plan,'plan_sha256':sha(o/a.plan),'trials':len(rows),'successful_prediction_readbacks':len(pairs),'new_fit_calls':0,'all_metrics_atol':1e-12,'development_only':True,'output_sha256':{f.name:sha(f) for f in dest.glob('*.csv')},'script_sha256':sha(Path(__file__))})
    print(pd.DataFrame(outcomes).sort_values(['branch','low_AP_min'],ascending=[True,False]).to_string(index=False))
if __name__=='__main__':main()
