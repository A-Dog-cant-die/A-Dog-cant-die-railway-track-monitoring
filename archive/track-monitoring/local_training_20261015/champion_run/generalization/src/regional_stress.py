"""Label-free, no-fit regional support and fixed gain/polarity stress diagnostic.

Reuses audited v11 inference code; reads only frozen 36 waveform sources. Never
loads target labels, alters inputs, fits a scaler or changes model coefficients.
"""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse,datetime,hashlib,json,pickle,sys,time,traceback
import numpy as np
import pandas as pd
import h5py
from scipy.io import loadmat
from scipy.stats import spearmanr

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def nsha(x):
    return hashlib.sha256(json.dumps(list(x.shape)).encode()+b'\0'+np.asarray(x,dtype='<f8',order='C').tobytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project-root',required=True);ap.add_argument('--prior-root',required=True);ap.add_argument('--output-root',required=True);a=ap.parse_args()
    root=Path(a.project_root).resolve();prior=Path(a.prior_root).resolve();out=Path(a.output_root).resolve();out.mkdir(parents=True,exist_ok=True)
    for n in ['features','logs']: (out/n).mkdir(exist_ok=True)
    sys.path.insert(0,str(prior/'src'))
    from signals import features,transforms
    from ranking_core import predict,base_transform
    selected=prior/'generalization/local_diagnostic/FROZEN_SELECTED_SOURCES.csv'
    prev=prior/'generalization/local_diagnostic/WAVEFORM_READ_RECEIPTS.json'
    rows=pd.read_csv(selected);assert len(rows)==12 and rows.variant_id.is_unique
    sourceh={r['path']:r['sha256_after'] for r in json.loads(prev.read_text(encoding='utf-8'))}
    rawlogs=list(root.glob('*/data_files/track_maintenance_logs/track_logs.csv'));assert len(rawlogs)==1
    data=rawlogs[0].parents[1]
    conditions=[('original',[1,1,1]),('all_gain_090',[.9,.9,.9]),('all_gain_110',[1.1,1.1,1.1])]
    for c in range(3):
        for gain in [.9,1.1]:
            mult=[1.,1.,1.];mult[c]=gain;conditions.append((f'c{c+1}_gain_{int(gain*100):03d}',mult))
    for c in range(3):
        mult=[1.,1.,1.];mult[c]=-1.;conditions.append((f'c{c+1}_polarity_flip',mult))
    model=prior/'models/CR136_051.pkl';modelhash=sha(model)
    codepaths=['src/signals.py','src/legacy_frontends.py','src/ranking_core.py','src/fast_pair_solver.py']
    expected={p:sha(prior/p) for p in codepaths}
    protocol={'status':'frozen_before_new_waveform_read','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'task':'unlabeled_regional_support_and_fixed_gain_polarity_stress','population':'v11 selected 12 LRV4306 records in 2016, 4 each Region2/5/8; unchanged convenience sample','selection_sha256':sha(selected),'prior_waveform_receipts_sha256':sha(prev),'source_model':'v11 CR136_051','model_sha256':modelhash,'source_code_sha256':expected,'new_code_sha256':sha(__file__),'conditions':dict(conditions),'features':'complete-record RAW136 and record-local PCA_COMPONENT136 from unchanged v11 code; float32; concatenate RAW then PCA','labels_read':False,'target_fit_calls':0,'frequency':'cycles/sample, no physical Hz claim','inference':'frozen v11 model only; training numerical guard/scaler untouched','statistics':'finite scores, z range/support, nearest training distance, frozen score changes normalized by training score SD, within-12 rank stability','limitations':['No AP or healthy/fault labels; no independent Region5 confirmation','Polarity and gain are synthetic stress, not verified physical sensor errors','Same held-out convenience records; no regional population estimates','The frozen model score is a ranking score, not a probability','No new calibration or label-informed clipping; negative scores do not establish health']}
    frozen=out/'REGIONAL_STRESS_PROTOCOL_FREEZE.json'
    if frozen.exists():
        old=json.loads(frozen.read_text(encoding='utf-8'))
        for k in ['selection_sha256','source_code_sha256','new_code_sha256','model_sha256','conditions']:assert old[k]==protocol[k],k
    else:dump(frozen,protocol)
    rows[['variant_id','region','actual_day','direction_code','GPS_numeric_identity','acquisition_split_group']].to_csv(out/'RECORD_INDEX.csv',index=False)
    with model.open('rb') as f: bundle=pickle.load(f)
    assert bundle['spec']['representation']=='S' and bundle['spec']['dimensions']==136 and len(bundle['keep'])==272
    # Training source members come from the frozen model, not new-region labels.
    source_index=pd.read_csv(prior/'inputs/source_records_label_free.csv').set_index('variant_id')
    ids=bundle['spec']['training_ids'];ix=source_index.loc[ids].matrix_row_index.to_numpy(int)
    train=np.c_[np.load(prior/'features/matrices/RAW.npy')[ix],np.load(prior/'features/matrices/PCA_COMPONENT.npy')[ix]].astype(float)
    ztrain=base_transform(bundle,train);scoretrain=predict(bundle,train);score_sd=float(scoretrain.std());assert score_sd>0
    trainmin=ztrain.min(0);trainmax=ztrain.max(0)
    allfeatures={name:[] for name,_ in conditions};receipts=[];failures=[];records=[];t0=time.perf_counter()
    for row in rows.to_dict('records'):
        key=hashlib.sha256(row['variant_id'].encode()).hexdigest();cache=out/'features'/f'{key}.npz';receipt=cache.with_suffix('.json');rt=time.perf_counter()
        try:
            if cache.exists() and receipt.exists():
                r=json.loads(receipt.read_text(encoding='utf-8'));assert r['protocol_sha256']==sha(frozen) and r['cache_sha256']==sha(cache)
                for src in r['sources']:assert sha(root/src['path'])==src['sha256_after']
                with np.load(cache) as z:values={n:z[n] for n,_ in conditions}
            else:
                arrays=[];sources=[]
                for c in [1,2,3]:
                    path=data/row['vehicle']/'accelerometer_data'/json.loads(row['selected_accel_files'])[str(c)];rel=path.relative_to(root).as_posix();h=sha(path);assert sourceh[rel]==h
                    if h5py.is_hdf5(path):
                        with h5py.File(path,'r') as f:x=np.asarray(f['save_var'],dtype=float).reshape(-1)
                    else:x=np.asarray(loadmat(path,variable_names=['save_var'])['save_var'],dtype=float).reshape(-1)
                    assert len(x)>=1024 and np.isfinite(x).all();arrays.append(x)
                    sources.append({'path':rel,'bytes':path.stat().st_size,'sha256_before':h,'numeric_sha256':nsha(x),'samples':len(x)})
                assert len({len(x) for x in arrays})==1;raw=np.stack(arrays);del arrays;values={}
                for name,mult in conditions:
                    signal=raw*np.asarray(mult)[:,None];component,detail=transforms(signal,'PCA_COMPONENT')
                    values[name]=np.stack([features(signal),features(component)])
                    del signal,component
                del raw
                for s in sources:s['sha256_after']=sha(root/s['path']);assert s['sha256_after']==s['sha256_before']
                np.savez_compressed(cache,**values)
                with np.load(cache) as z:
                    for n,v in values.items():assert np.array_equal(z[n],v) and v.shape==(2,136) and np.isfinite(v).all()
                r={'variant_id':row['variant_id'],'protocol_sha256':sha(frozen),'sources':sources,'cache_sha256':sha(cache),'seconds':time.perf_counter()-rt,'record_local_covariance_decompositions':len(conditions),'model_fit_calls':0};dump(receipt,r)
            receipts.append(r)
            for name,_ in conditions:
                f=values[name].reshape(1,-1).astype(float);allfeatures[name].append(f.ravel());z=base_transform(bundle,f);score=float(predict(bundle,f)[0])
                nearest=float(np.sqrt(((ztrain-z)**2).sum(1)).min())
                records.append({'variant_id':row['variant_id'],'region':row['region'],'actual_day':row['actual_day'],'direction_code':row['direction_code'],'condition':name,'score':score,'max_abs_z':float(np.abs(z).max()),'fraction_coordinates_outside_training_minmax':float(((z<trainmin)|(z>trainmax)).mean()),'nearest_training_standardized_euclidean':nearest,'finite_score':bool(np.isfinite(score))})
            print(json.dumps({'completed':len(receipts),'variant_id':row['variant_id'],'seconds':time.perf_counter()-t0}),flush=True)
        except Exception as e:
            failures.append({'variant_id':row['variant_id'],'error':repr(e),'traceback':traceback.format_exc()});print(traceback.format_exc(),flush=True)
        dump(out/'SOURCE_READ_RECEIPTS.json',receipts);dump(out/'FAILURES.json',failures)
    assert not failures,failures
    for name,_ in conditions:
        arr=np.asarray(allfeatures[name],dtype=np.float32);assert arr.shape==(12,272);np.save(out/'features'/f'{name}.npy',arr)
        assert np.array_equal(np.load(out/'features'/f'{name}.npy'),arr)
    df=pd.DataFrame(records);base=df[df.condition=='original'].set_index('variant_id').score
    df['original_score']=df.variant_id.map(base);df['score_change']=df.score-df.original_score;df['absolute_score_change_in_train_sd']=df.score_change.abs()/score_sd
    df.to_csv(out/'FROZEN_MODEL_STRESS_SCORES.csv',index=False)
    back=pd.read_csv(out/'FROZEN_MODEL_STRESS_SCORES.csv',float_precision='round_trip');assert len(back)==144 and not back.duplicated(['variant_id','condition']).any() and np.array_equal(back.score.to_numpy(),df.score.to_numpy())
    summary=[]
    for name,g in back.groupby('condition',sort=False):
        g=g.set_index('variant_id').loc[rows.variant_id]
        summary.append({'condition':name,'records':len(g),'median_absolute_score_change_in_train_sd':g.absolute_score_change_in_train_sd.median(),'maximum_absolute_score_change_in_train_sd':g.absolute_score_change_in_train_sd.max(),'spearman_vs_unperturbed':float(spearmanr(g.original_score,g.score).statistic),'median_max_abs_z':g.max_abs_z.median(),'max_abs_z':g.max_abs_z.max(),'median_fraction_coordinates_outside_training_minmax':g.fraction_coordinates_outside_training_minmax.median()})
    pd.DataFrame(summary).to_csv(out/'STRESS_SUMMARY.csv',index=False)
    back[back.condition=='original'].groupby('region')[['score','max_abs_z','fraction_coordinates_outside_training_minmax','nearest_training_standardized_euclidean']].agg(['min','median','max']).to_csv(out/'UNPERTURBED_REGIONAL_SUPPORT.csv')
    assert sha(model)==modelhash and all(sha(prior/p)==h for p,h in expected.items())
    sources=[s for r in receipts for s in r['sources']]
    devhashes=set(source_index[[f'c{c}_numeric_sha256' for c in [1,2,3]]].to_numpy().ravel())
    duplicates=[s for s in sources if s['numeric_sha256'] in devhashes]
    dump(out/'REGIONAL_STRESS_RECEIPT.json',{'status':'complete','records':12,'conditions':len(conditions),'model_score_rows':len(back),'source_waveforms':len(sources),'source_bytes_read':sum(s['bytes'] for s in sources),'source_hashes_unchanged':all(s['sha256_before']==s['sha256_after'] for s in sources),'new_waveform_numeric_intersection_with_363_development_records':duplicates,'source_index_sha256':sha(prior/'inputs/source_records_label_free.csv'),'training_reference_records':len(train),'training_score_sd':score_sd,'train_max_abs_z':float(np.abs(ztrain).max()),'model_sha256':modelhash,'protocol_sha256':sha(frozen),'prediction_csv_sha256':sha(out/'FROZEN_MODEL_STRESS_SCORES.csv'),'model_fit_calls':0,'confirmation_predictions':0,'AP_computed':False,'target_labels_read':False,'record_local_covariance_decompositions':144,'seconds':time.perf_counter()-t0})
if __name__=='__main__':main()
