"""Fixed source-noise-strength screen on common private-data queries."""
from __future__ import annotations
import csv,json,sys,time
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from run_railway_matched_nonlinear_probe import feat,dump,sha,load_noise,score,fit_one,mix,indices_for_fold

OUT=ROOT/'results/railway_source_noise_level_paired_probe_20261203'
RECIPES={'mild':[-5,-10],'matched':[-10,-15],'strong':[-15,-20]}
OFFSETS=[0,3,6]
REPEATS=[0,1,2]
TARGET_SNRS=[-10,-15]

def main():
 start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
 protocol={'date':'2026-12-03','task':'source noise-strength ablation for the known early temporal block failure',
  'private_partition':'historical split==0 only; 2720 windows',
  'source_augmentation_recipes_db':RECIPES,'augmentation_count':'one noisy observation per source waveform plus clean source; matched number of rows across recipes',
  'support':'8 class-labeled windows per class at each of fixed local spread offsets 0,3,6',
  'query':'reuse common 176 query rows per fold from support_noise_repeat probe; 22/class; +/-2 position guards',
  'target_conditions':'clean once; -10/-15 dB with the same three target-noise assignments per fold as prior probe',
  'model':'domain-balanced LogisticRegression C=1; source and support total weights 50:50; only this strongest simple diagnostic selected before run',
  'features':'128D raw log-STFT temporal mean/std; scaler fitted separately on each source clean+noisy recipe only',
  'noise_partition':'training and target noise category/source ID/audio hash disjoint; identical source noise clips across recipes; only target SNR changes across conditions',
  'selection':'fixed recipes and all results reported; no query-label tuning',
  'correction':'Paired v2: source noise clips and high/low SNR assignment fixed from the existing repeat probe; matched recipe must reproduce prior predictions. V1 shuffled high/low assignments separately by recipe.',
  'label_map':{'0':'healthy','1':'inner mild','2':'inner moderate','3':'inner severe','4':'outer mild','5':'outer moderate','6':'outer severe','7':'rolling element'},
  'limits':['This tests synthetic noise strengths only; it does not establish real onboard-noise robustness.',
   'Repeatedly explored recordings; time folds are not independent bearings.',
   'One source noise clip per segment and three target noise assignments; finite noise sampling.',
   'Later support labels may be used for earlier queries; offline retrospective diagnosis only.',
   'Clean results and noisy results are both retained; no recipe is selected for confirmatory claims.'],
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
 clean=feat(wave);allrows=[];allpred=[];allwarnings=[]
 with threadpool_limits(limits=2):
  for fold in range(5):
   cp=OUT/f'fold{fold:02d}.json'
   if cp.exists():
    done=json.loads(cp.read_text(encoding='utf-8'));allrows+=done['metrics'];allpred+=done['predictions'];allwarnings+=done['warnings'];continue
   t0=time.perf_counter();ref=json.loads((ROOT/f'results/railway_support_noise_repeat_probe_20261203/fold{fold:02d}_receipt.json').read_text(encoding='utf-8'))
   source=np.array(ref['source_indices']);target=np.array(ref['target_indices']);query=np.array(ref['query_indices']);si=np.array([lookup[int(v)] for v in source]);ti=np.array([lookup[int(v)] for v in target]);qp=np.flatnonzero(np.isin(target,query))
   assert len(query)==176 and np.all(split[np.r_[source,target]]==0)
   pools,noise_receipt=load_noise(fold);assert noise_receipt==ref['noise_pools']
   source_asg=np.array(ref['source_noise_assignment']);assert len(source_asg)==len(source)
   source_pos=np.unique(seg[source]);target_features={'clean':clean[ti]};target_assignments={}
   for rep in REPEATS:
    tr=ref['target_noise_receipts'][str(rep)];asg=np.array(tr['assignment']);target_assignments[str(rep)]=asg.tolist()
    for snr in TARGET_SNRS:
     mixed,measured=mix(wave[ti],pools['val'][asg],snr);np.testing.assert_allclose(measured,snr,atol=1e-6)
     target_features[f'{snr}dB_r{rep}']=feat(mixed)
   rows=[];predrows=[];warns=[];source_snr_draws={}
   for recipe,levels in RECIPES.items():
    base_snr=np.asarray(ref['source_snr']);assert set(np.unique(base_snr))=={-10,-15};source_snr=base_snr+{'mild':5,'matched':0,'strong':-5}[recipe];source_snr_draws[recipe]=source_snr.tolist()
    mixed,measured=mix(wave[si],pools['train'][source_asg],source_snr);np.testing.assert_allclose(measured,source_snr,atol=1e-6)
    srcfeat=np.concatenate([clean[si],feat(mixed)]);del mixed
    scaler=StandardScaler().fit(srcfeat);zs=scaler.transform(srcfeat);srcy=np.tile(y[source],2)
    for offset in OFFSETS:
     support=target[np.isin(seg[target],ref['support_schedules'][str(offset)]['8'])];sp=np.flatnonzero(np.isin(target,support))
     assert len(support)==64 and np.array_equal(np.bincount(y[support],minlength=8),np.full(8,8))
     for condition,raw in target_features.items():
      zt=scaler.transform(raw);fitx=np.r_[zs,zt[sp]];fity=np.r_[srcy,y[support]]
      model,ww=fit_one('logistic_domain_balanced',fitx,fity,len(zs));pred=model.predict(zt[qp]);row={'fold':fold,'recipe':recipe,'levels_db':levels,'offset':offset,'support_per_class':8,'condition':condition,**score(y[query],pred)};rows.append(row)
      warns.extend({'recipe':recipe,'offset':offset,'condition':condition,'warning':w} for w in ww)
      predrows.extend({'fold':fold,'recipe':recipe,'offset':offset,'condition':condition,'array_index':int(ix),'label':int(yy),'prediction':int(pp)} for ix,yy,pp in zip(query,y[query],pred))
      if fold==0 and offset==6:print(f"fold0 {recipe} {condition} F1={row['macro_f1']:.4f} healthy={row['healthy_recall']:.3f}",flush=True)
   receipt={'fold':fold,'source_indices':source.tolist(),'target_indices':target.tolist(),'query_indices':query.tolist(),'source_noise_assignment':source_asg.tolist(),'target_noise_assignments':target_assignments,'source_snr_by_recipe':source_snr_draws,'noise_pools':noise_receipt}
   dump(OUT/f'fold{fold:02d}_receipt.json',receipt);done={'metrics':rows,'predictions':predrows,'warnings':warns,'seconds':time.perf_counter()-t0};dump(cp,done);allrows+=rows;allpred+=predrows;allwarnings+=warns;print(f'FOLD {fold} COMPLETE {done["seconds"]:.1f}s',flush=True)
 for fn,items in [('fold_metrics.csv',allrows),('predictions.csv',allpred)]:
  with (OUT/fn).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
 dump(OUT/'summary.json',{'protocol':protocol,'fold_metrics':allrows,'warnings':allwarnings,'runtime_seconds':time.perf_counter()-start})
 print(f'COMPLETE groups={len(allrows)} predictions={len(allpred)} warnings={len(allwarnings)} seconds={time.perf_counter()-start:.1f}',flush=True)

if __name__=='__main__':main()

