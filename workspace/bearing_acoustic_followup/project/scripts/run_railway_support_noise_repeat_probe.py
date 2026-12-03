"""Repeat target noise draws and support-time offsets on private train partition."""
from __future__ import annotations
import csv, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from run_railway_matched_nonlinear_probe import (feat,dump,sha,load_noise,score,fit_one,
    SEED,METHODS,CONDITIONS,mix,paired_assignment,indices_for_fold)

OUT=ROOT/'results/railway_support_noise_repeat_probe_20261203'
OFFSETS=[0,3,6]
REPEATS=[0,1,2]
METHODS_USE=['logistic_domain_balanced','rbf_domain_balanced']

def supports(pos,offset,k):
    if k==4: rel=[0,17,34,51]
    elif k==8: rel=[0,1,17,18,34,35,51,52]
    else: raise ValueError(k)
    ans=[int(pos[j+offset]) for j in rel]
    return ans

def main():
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    protocol={'date':'2026-12-03','task':'repeat target-noise draws and label-time-offset schedules using private bearing data',
      'bearing_partition':'historical split==0 only (2720 signal windows); historical validation/test signals are never loaded',
      'folds':'five contiguous blocked time folds, two-position inter-fold guard from existing protocol',
      'support_offsets_in_fold_local_positions':{'offset0':0,'offset3':3,'offset6':6},
      'support_positions':'k4=[0,17,34,51]+offset; k8=[0,1,17,18,34,35,51,52]+offset',
      'common_query':'same query for every offset and k; exclude union of all candidate support positions and +/-2 positions. Expected 22 windows/class, 176/fold.',
      'conditions':'clean once; -10/-15 dB each with three independently seeded assignments from target noise pool',
      'noise_seeds':'target assignment seed = 20261203 + 1009*fold + 7919*(repeat+1); same noise realization shared across all classes at a segment index and across offsets/methods',
      'noise_source_separation':'training and target noise category/source ID/audio hash disjoint; test noise array not loaded',
      'source_fit':'same clean + one fixed -10/-15 dB augmentation per source window; source-only scaler',
      'models':METHODS_USE,'parameters':{'logistic_C':1.0,'rbf_C':1.0,'rbf_gamma':1/128,'source_target_total_weight':'50:50'},
      'label_semantics':'0 healthy; 1 inner mild; 2 inner moderate; 3 inner severe; 4 outer mild; 5 outer moderate; 6 outer severe; 7 rolling-element fault',
      'label_availability':'class-stratified target labels; this is an offline oracle support-position diagnostic, not a deployment sampling algorithm',
      'selection':'all offsets, noise repeats, models, budgets and conditions fixed before scoring; no parameter search or query-label fitting',
      'limits':['Repeatedly viewed development recordings, exploratory rather than blind confirmation.',
        'Physical bearing/acquisition identities are unverified; windows/folds/noise draws are not independent bearing replicates.',
        'Only three target noise draws and one fixed source augmentation; limited Monte Carlo coverage.',
        'Changing offsets also changes temporal proximity/coverage. This is a robustness check for the earlier observation, not an algorithm novelty claim.',
        'Candidate query count differs from earlier 320-query and 464-query screens; compare only within this protocol.'],
      'script_sha256':sha(Path(__file__)),'dependency_sha256':sha(ROOT/'scripts/run_railway_matched_nonlinear_probe.py')}
    protocol=json.loads(json.dumps(protocol))
    if (OUT/'protocol.json').exists(): assert json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))==protocol
    dump(OUT/'protocol.json',protocol)
    if (OUT/'summary.json').exists(): print('Already complete; retained.',flush=True);return
    (OUT/'script_snapshot.py').write_bytes(Path(__file__).read_bytes())
    y=np.load(ROOT/'data/bearing_labels.npy');split=np.load(ROOT/'data/bearing_split.npy');seg=np.load(ROOT/'data/bearing_segment.npy')
    allowed=np.flatnonzero(split==0);assert len(allowed)==2720
    lookup={int(v):i for i,v in enumerate(allowed)}
    mmap=np.load(ROOT/'data/bearing_signals.npy',mmap_mode='r');wave=np.asarray(mmap[allowed],dtype=np.float32);del mmap
    clean=feat(wave);allrows=[];allpred=[];allwarn=[]
    with threadpool_limits(limits=2):
      for fold in range(5):
        checkpoint=OUT/f'fold{fold:02d}.json'
        if checkpoint.exists():
            done=json.loads(checkpoint.read_text(encoding='utf-8'));allrows+=done['metrics'];allpred+=done['predictions'];allwarn+=done['warnings'];continue
        t0=time.perf_counter();source,target,pos,guards=indices_for_fold(y,split,seg,fold)
        schedules={str(off):{str(k):supports(pos,off,k) for k in (4,8)} for off in OFFSETS}
        support_local_union=set()
        for off in OFFSETS:
          for k in (4,8):
            rel=([0,17,34,51] if k==4 else [0,1,17,18,34,35,51,52])
            support_local_union.update(j+off for j in rel)
        excluded_local={j for v in support_local_union for j in range(max(0,v-2),min(len(pos),v+3))}
        qlocal=[j for j in range(len(pos)) if j not in excluded_local]
        qpos=[pos[j] for j in qlocal]
        query=target[np.isin(seg[target],qpos)];si=np.array([lookup[int(i)] for i in source]);ti=np.array([lookup[int(i)] for i in target]);qp=np.flatnonzero(np.isin(target,query))
        assert len(qpos)==22 and len(query)==176 and np.array_equal(np.bincount(y[query],minlength=8),np.full(8,22))
        pools,noise_receipt=load_noise(fold);source_seed=SEED+1009*fold
        source_asg=paired_assignment(seg[source],len(pools['train']),source_seed);sp=np.unique(seg[source]);sn=np.resize(np.array([-10,-15]),len(sp));np.random.default_rng(source_seed+55).shuffle(sn);sl=dict(zip(sp.tolist(),sn.tolist()));source_snr=np.array([sl[int(x)] for x in seg[source]])
        mixed,measured=mix(wave[si],pools['train'][source_asg],source_snr);np.testing.assert_allclose(measured,source_snr,atol=1e-6)
        source_x=np.concatenate([clean[si],feat(mixed)]);del mixed
        scaler=StandardScaler().fit(source_x);zs=scaler.transform(source_x);source_y=np.tile(y[source],2)
        target_features={'clean':clean[ti]}; target_receipts={}
        # One paired realization per repeat; the same realization feeds every offset/model.
        for rep in REPEATS:
          seed=SEED+1009*fold+7919*(rep+1);asg=paired_assignment(seg[target],len(pools['val']),seed)
          target_receipts[str(rep)]={'seed':seed,'assignment':asg.tolist()}
          for snr in (-10,-15):
            mixed,measured=mix(wave[ti],pools['val'][asg],snr);np.testing.assert_allclose(measured,snr,atol=1e-6)
            target_features[f'{snr}dB_r{rep}']=feat(mixed)
        del mixed,pools
        rec={'fold':fold,'source_indices':source.tolist(),'target_indices':target.tolist(),'query_indices':query.tolist(),
             'fold_positions':pos,'guard_positions':guards,'support_schedules':schedules,'excluded_local_positions':sorted(excluded_local),'query_local_positions':qlocal,
             'source_noise_assignment':source_asg.tolist(),'source_snr':source_snr.tolist(),'target_noise_receipts':target_receipts,'noise_pools':noise_receipt}
        rows=[];predrows=[];warnings_all=[]
        for off in OFFSETS:
          for k in (4,8):
            suppidx=np.array(schedules[str(off)][str(k)]);support=target[np.isin(seg[target],suppidx)];support_local=np.flatnonzero(np.isin(target,support))
            assert np.array_equal(np.bincount(y[support],minlength=8),np.full(8,k)) and not np.intersect1d(query,support).size
            assert np.min(np.abs(seg[query,None]-seg[support][None,:]))>2
            conditions=[('clean',target_features['clean'])]+[(f'{snr}dB_r{rep}',target_features[f'{snr}dB_r{rep}']) for rep in REPEATS for snr in (-10,-15)]
            for cond,features in conditions:
              zt=scaler.transform(features);xfit=np.concatenate([zs,zt[support_local]]);yfit=np.r_[source_y,y[support]]
              for method in METHODS_USE:
                t=time.perf_counter();model,ww=fit_one(method,xfit,yfit,len(zs));pred=model.predict(zt[qp]);row={'fold':fold,'offset':off,'support_per_class':k,'condition':cond,'method':method,**score(y[query],pred),'fit_predict_seconds':time.perf_counter()-t}
                rows.append(row);warnings_all.extend({'offset':off,'k':k,'condition':cond,'method':method,'warning':w} for w in ww)
                predrows.extend({'fold':fold,'offset':off,'support_per_class':k,'condition':cond,'method':method,'array_index':int(ix),'label':int(yy),'prediction':int(pp)} for ix,yy,pp in zip(query,y[query],pred))
                if fold==0 and k==8: print(f"fold0 offset={off} {cond} {method} F1={row['macro_f1']:.4f} health={row['healthy_recall']:.3f}",flush=True)
        dump(OUT/f'fold{fold:02d}_receipt.json',rec);done={'metrics':rows,'predictions':predrows,'warnings':warnings_all,'seconds':time.perf_counter()-t0};dump(checkpoint,done)
        allrows+=rows;allpred+=predrows;allwarn+=warnings_all;print(f'FOLD {fold} COMPLETE {done["seconds"]:.1f}s',flush=True)
    for filename,records in [('fold_metrics.csv',allrows),('predictions.csv',allpred)]:
      with (OUT/filename).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    dump(OUT/'summary.json',{'protocol':protocol,'fold_metrics':allrows,'warnings':allwarn,'runtime_seconds':time.perf_counter()-start})
    print(f'COMPLETE rows={len(allrows)} predictions={len(allpred)} warnings={len(allwarn)} seconds={time.perf_counter()-start:.1f}',flush=True)

if __name__=='__main__':main()

