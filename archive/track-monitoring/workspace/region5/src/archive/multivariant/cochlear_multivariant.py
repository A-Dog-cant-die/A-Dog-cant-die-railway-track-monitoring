"""
Region 5 Cochlear Front-End — MULTI-VARIANT experiment for tamping.
Tests 5 cochlear feature variants from the same GammaTone cochleogram.
"""
import sys, os, time, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.signal import medfilt, decimate
from scipy.stats import skew, kurtosis
import scipy.io as sio
import h5py

sys.path.insert(0, str(Path("d:/RAILWAY/workspace/region5/src")))
from cochlear_features import design_filterbank, apply_filterbank

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT=Path("d:/RAILWAY")
WORKSPACE=ROOT/"workspace/region5"
ACCEL_DIR=ROOT/"railwaydata/data_files/LRV4306/accelerometer_data"
GPS_DIR=ROOT/"railwaydata/data_files/LRV4306/gps_data"
GT_DIR=ROOT/"railwaydata/data_files/ground_truth_rail_layout_GPS"

R_EARTH,MAX_TRACK_DIST_M,MEDFILT_KERNEL=6371000.0,30.0,11
AXES=['x','y','z']

# ── Two filterbank configurations for ablation ──
FILTERBANK_CONFIGS={
    'coch_low':   {'f_min':5,  'f_max':200, 'n_ch':12, 'fs':1000},  # ultra-low-freq
    'coch_mid':   {'f_min':20, 'f_max':400, 'n_ch':18, 'fs':2000},  # mid-range
    'coch_wide':  {'f_min':20, 'f_max':1000,'n_ch':24, 'fs':3200},  # wider coverage
}

def haversine(lat1,lon1,lat2,lon2):
    phi1,phi2=np.radians(lat1),np.radians(lat2)
    dphi=np.radians(lat2-lat1); dlam=np.radians(lon2-lon1)
    a=np.sin(dphi/2)**2+np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R_EARTH*2*np.arctan2(np.sqrt(a),np.sqrt(1-a))

def load_mat(fp,is_gps=False):
    key='save_var_gps' if is_gps else 'save_var'
    alt='save_var' if is_gps else 'save_var_gps'
    try:
        d=sio.loadmat(str(fp)).get(key)
        if d is None: d=sio.loadmat(str(fp)).get(alt)
        return d
    except NotImplementedError:
        with h5py.File(str(fp),'r') as f:
            d=f.get(key)
            if d is None: d=f.get(alt)
            return d[:]

def load_track(region=5):
    gt=pd.read_csv(GT_DIR/f"region{region}_inbound.csv",header=None)
    return {'mileage':gt[0].values.astype(np.float64),'lat':gt[1].values.astype(np.float64),'lon':gt[2].values.astype(np.float64)}

def gps_to_mileage(lat_arr,lon_arr,track):
    n=len(lat_arr); m=np.zeros(n); sw=200; li=0
    for i in range(n):
        if i==0: d=haversine(lat_arr[i],lon_arr[i],track['lat'],track['lon']); li=int(np.argmin(d))
        else:
            lo=max(0,li-sw); hi=min(len(track['mileage']),li+sw)
            d=haversine(lat_arr[i],lon_arr[i],track['lat'][lo:hi],track['lon'][lo:hi]); li=lo+int(np.argmin(d))
        m[i]=track['mileage'][li]
    return m

def extract_cochlear_features(segment, filters, f_centers):
    """Extract MULTIPLE feature variants from a single cochleogram pass."""
    n_ch=len(filters)
    x=segment-np.mean(segment)
    coch=apply_filterbank(x, filters)
    coch_rect=np.maximum(coch,0)
    envelope=np.abs(hilbert(coch_rect, axis=0))

    features={}
    eps=1e-10

    # ── Variant A: Per-channel RMS energy ──
    ch_rms=np.sqrt(np.mean(envelope**2, axis=0))
    for i in range(n_ch): features[f'ch_rms_{i}']=float(ch_rms[i])

    # ── Variant B: Band-aggregated energy (3 bands: low/mid/high) ──
    ch_per_band=max(1,n_ch//3)
    for band_i,band_name in enumerate(['low','mid','high']):
        lo=band_i*ch_per_band; hi=min((band_i+1)*ch_per_band, n_ch)
        features[f'band_{band_name}_rms']=float(np.sqrt(np.mean(ch_rms[lo:hi]**2)))
        features[f'band_{band_name}_peak']=float(np.max(ch_rms[lo:hi])) if hi>lo else 0.0
        if hi>lo:
            features[f'band_{band_name}_centroid']=float(np.sum(f_centers[lo:hi]*ch_rms[lo:hi])/(np.sum(ch_rms[lo:hi])+eps))

    # ── Variant C: Spectral shape (centroid, spread, skew, kurtosis of cochleogram) ──
    weights=ch_rms/(ch_rms.sum()+eps)
    centroid=np.sum(f_centers*weights)
    spread=np.sqrt(np.sum(((f_centers-centroid)**2)*weights))
    ch_db=10*np.log10(ch_rms+eps)
    features['spec_centroid']=float(centroid)
    features['spec_spread']=float(spread)
    features['spec_skew']=float(skew(ch_db)) if len(ch_db)>2 else 0.0
    features['spec_kurtosis']=float(kurtosis(ch_db)) if len(ch_db)>3 else 0.0
    features['spec_flatness']=float(np.exp(np.mean(np.log(ch_rms+eps)))/(np.mean(ch_rms)+eps))

    # ── Variant D: Modulation features ──
    env_sum=np.sum(envelope, axis=1)
    env_ac=env_sum-np.mean(env_sum)
    features['mod_depth']=float(np.std(env_sum)/(np.mean(env_sum)+eps))
    features['mod_rate']=float(np.sum(np.diff(np.signbit(env_ac))!=0)/len(env_ac))
    features['mod_burstiness']=float(np.max(env_sum)/(np.mean(env_sum)+eps))
    # Per-band modulation
    for band_i,band_name in enumerate(['low','mid','high']):
        lo=band_i*ch_per_band; hi=min((band_i+1)*ch_per_band, n_ch)
        band_env=np.sum(envelope[:,lo:hi], axis=1)
        features[f'mod_{band_name}_depth']=float(np.std(band_env)/(np.mean(band_env)+eps))

    # ── Variant E: Inter-channel correlation (cochlear coupling) ──
    corrs=[]
    for i in range(0,n_ch-1,3):
        if np.std(envelope[:,i])>eps and np.std(envelope[:,i+1])>eps:
            c=np.corrcoef(envelope[:,i],envelope[:,i+1])[0,1]
            corrs.append(c if not np.isnan(c) else 0.0)
    features['coupling_mean']=float(np.mean(corrs)) if corrs else 0.0
    features['coupling_std']=float(np.std(corrs)) if len(corrs)>1 else 0.0

    return features

from scipy.signal import hilbert

# ── Pre-design filterbanks ──
print("Designing filterbanks...")
filterbanks={}
for name,cfg in FILTERBANK_CONFIGS.items():
    filters,fc=design_filterbank(cfg['f_min'],cfg['f_max'],cfg['n_ch'],cfg['fs'])
    filterbanks[name]={'filters':filters,'f_centers':fc,'cfg':cfg}
    print(f"  {name}: {cfg['n_ch']}ch {cfg['f_min']}-{cfg['f_max']}Hz @ {cfg['fs']}Hz")

# ── Build manifest ──
print("\nBuilding pass manifest...")
accel_files=defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
for f in sorted(os.listdir(ACCEL_DIR)):
    if not f.endswith('.mat'): continue
    parts=f.replace('.mat','').split('_')
    if len(parts)>=7 and parts[4]=='5':
        accel_files[(parts[1],parts[2])][parts[3]][parts[5]][int(parts[6])]=str(ACCEL_DIR/f)

gps_files=defaultdict(dict)
for f in sorted(os.listdir(GPS_DIR)):
    if not f.endswith('.mat'): continue
    parts=f.replace('.mat','').replace('gps','').split('_')
    if len(parts)>=6 and parts[4]=='5':
        gps_files[(parts[1],parts[2])][parts[5]]=str(GPS_DIR/f)

valid_passes=[]
for (ds,dp),groups in sorted(accel_files.items()):
    for grp,directions in groups.items():
        for direction,channels in directions.items():
            gp=gps_files.get((ds,dp),{}).get(direction)
            if gp and len(channels)>=3:
                valid_passes.append({'pass_id':f'{ds}_{dp}_{grp}_{direction}',
                    'gps_path':gp,'channels':dict(sorted(channels.items())[:3])})
print(f"Valid passes: {len(valid_passes)}")

windows_df=pd.read_parquet(WORKSPACE/"data_processed/windows_region5.parquet")

# ── Process ──
N_PASSES=min(120, len(valid_passes))
process_passes=valid_passes[:N_PASSES]
track=load_track(5)
all_features=[]; n_failed=0; t0=time.time()

for pi,p in enumerate(process_passes):
    p_wins=windows_df[windows_df['pass_id']==p['pass_id']]
    if len(p_wins)==0: continue

    try:
        gps=load_mat(p['gps_path'],is_gps=True)
        lon=gps[:,0].astype(np.float64); lat=gps[:,1].astype(np.float64); ts_d=gps[:,4].astype(np.float64)
        v=~(np.isnan(lat)|np.isnan(lon)|np.isnan(ts_d)); lat,lon,ts_d=lat[v],lon[v],ts_d[v]
        _,u=np.unique(np.column_stack([lat,lon,ts_d]),axis=0,return_index=True); u.sort(); lat,lon,ts_d=lat[u],lon[u],ts_d[u]
        if len(lat)>1:
            ds=np.array([haversine(lat[j-1],lon[j-1],lat[j],lon[j]) for j in range(1,len(lat))])
            jumps=np.where(ds>100)[0]
            if len(jumps)>0:
                segs=[]; st=0
                for j in jumps:
                    if j-st>=10: segs.append((st,j)); st=j
                if len(lat)-st>=10: segs.append((st,len(lat)))
                if segs:
                    best=max(segs,key=lambda s:s[1]-s[0])
                    lat,lon,ts_d=lat[best[0]:best[1]],lon[best[0]:best[1]],ts_d[best[0]:best[1]]
        if len(lat)<10: raise ValueError("too few GPS")

        hav=np.zeros(len(lat))
        for j in range(1,len(lat)): hav[j]=hav[j-1]+haversine(lat[j-1],lon[j-1],lat[j],lon[j])
        if len(hav)>=MEDFILT_KERNEL: hav=medfilt(hav,MEDFILT_KERNEL)
        inc=np.diff(hav)>0
        if not np.all(inc):
            lg=int(np.argmin(inc))+1 if not inc[0] else len(hav)
            lat,lon,ts_d=lat[:lg],lon[:lg],ts_d[:lg]; hav=hav[:lg]

        mile=gps_to_mileage(lat,lon,track)
        d2t=haversine(lat,lon,np.interp(mile,track['mileage'],track['lat']),
                      np.interp(mile,track['mileage'],track['lon']))
        good=d2t<MAX_TRACK_DIST_M
        if good.sum()<10: raise ValueError("GPS too far")
        ts_g,mile_g=ts_d[good],mile[good]

        axis_data={}
        for ai,ch in enumerate(sorted(p['channels'].keys())):
            axis_data[ai]=load_mat(p['channels'][ch],is_gps=False).flatten().astype(np.float64)
        min_len=min(len(v) for v in axis_data.values())

        t_sec=(ts_g-ts_g[0])*86400.0; t_norm=t_sec/(t_sec[-1]+1e-10)
        vib_idx=np.clip((t_norm*(min_len-1)).astype(np.int64),0,min_len-1)
        sort_idx=np.argsort(mile_g); m_sorted=mile_g[sort_idx]; v_sorted=vib_idx[sort_idx]

        for _,wr in p_wins.iterrows():
            ws,we=wr['window_start'],wr['window_end']
            feats={'pass_id':p['pass_id'],'center_pos':wr['center_pos']}

            for ai,aname in enumerate(AXES):
                v_data=axis_data.get(ai)
                if v_data is None:
                    for fb_name in FILTERBANK_CONFIGS:
                        n_ch=FILTERBANK_CONFIGS[fb_name]['n_ch']
                        for i in range(n_ch): feats[f'{aname}_{fb_name}_rms_{i}']=0.0
                    continue

                mask=(m_sorted>=ws)&(m_sorted<we)
                if mask.sum()<2: continue
                i0=max(0,int(v_sorted[mask].min())-10)
                i1=min(len(v_data),int(v_sorted[mask].max())+10)
                seg=v_data[i0:i1]

                # Apply each filterbank config
                for fb_name,fb in filterbanks.items():
                    cfg=fb['cfg']; filters=fb['filters']; f_centers=fb['f_centers']
                    ds_factor=max(1,6400//cfg['fs'])
                    if len(seg)>ds_factor*10:
                        seg_ds=decimate(seg.astype(np.float64),ds_factor,ftype='fir')
                    else: seg_ds=seg
                    if len(seg_ds)<64: continue

                    coch_feats=extract_cochlear_features(seg_ds, filters, f_centers)
                    for k,v in coch_feats.items():
                        feats[f'{aname}_{fb_name}_{k}']=float(v) if not np.isnan(float(v)) and not np.isinf(float(v)) else 0.0

            all_features.append(feats)

    except Exception as e:
        n_failed+=1
        if n_failed<=3: print(f"  FAIL {p['pass_id']}: {e}")

    if (pi+1)%30==0:
        elapsed=time.time()-t0
        eta=elapsed/(pi+1)*(len(process_passes)-pi-1)
        print(f"  [{pi+1}/{N_PASSES}] {elapsed:.0f}s, ETA {eta:.0f}s, n={len(all_features)}")

print(f"\nDone: {len(all_features)} records, {n_failed} failed, {time.time()-t0:.0f}s")

# ── Build feature dataframes and evaluate ──
feat_df=pd.DataFrame(all_features)
for col in feat_df.columns:
    if col not in ('pass_id','center_pos'):
        feat_df[col]=feat_df[col].fillna(0.0)

# Merge with existing
features_df=pd.read_parquet(WORKSPACE/"data_processed/features_region5_combined.parquet")
labels_df=pd.read_csv(WORKSPACE/"data_processed/labels_strict60_region5.csv")
merged=features_df.merge(feat_df,on=['pass_id','center_pos'],how='inner')
print(f"Merged: {len(merged)} windows")

# Build evaluation
labels_df['_key']=labels_df['pass_id']+'_'+labels_df['center_pos'].round(1).astype(str)
merged['_key']=merged['pass_id']+'_'+merged['center_pos'].round(1).astype(str)
key2idx={k:i for i,k in enumerate(merged['_key'].values)}
rng=np.random.RandomState(42)

for target in ['tamping','surfacing']:
    tgt=labels_df[labels_df['maintenance_type'].str.contains(target,na=False)]
    pos_set=set(tgt['_key'])&set(key2idx.keys())
    if len(pos_set)<3: continue
    pos_idx=np.array([key2idx[k] for k in pos_set],dtype=int)
    neg_pool=[k for k in merged['_key'] if k not in pos_set]
    NEG=8000
    neg_idx=np.array([key2idx[neg_pool[i]] for i in rng.choice(len(neg_pool),NEG,replace=False)],dtype=int)

    all_idx=np.concatenate([pos_idx,neg_idx])
    y_all=np.array([1]*len(pos_idx)+[0]*len(neg_idx))
    pass_arr=merged['pass_id'].values[all_idx]
    pos_per_pass={p:int(y_all[pass_arr==p].sum()) for p in np.unique(pass_arr)}
    fold_passes=sorted([p for p,c in pos_per_pass.items() if c>=5],key=lambda p:-pos_per_pass[p])[:30]

    print(f"\n{'='*60}")
    print(f"TARGET: {target} | Pos: {len(pos_idx)} | Neg: {NEG} | Folds: {len(fold_passes)}")
    print(f"Baseline PR: {len(pos_idx)/(len(pos_idx)+NEG):.4f}")
    print(f"{'='*60}")

    # Define feature variants
    energy_cols=[c for c in merged.columns if c.startswith('b')]
    stat_cols=[c for c in merged.columns if any(c.endswith(s) for s in
        ['rms','std','mean','skew','peak','crest_factor','clearance_factor','impulse_factor'])
        and not c.startswith('b') and '_coch_' not in c and '_cochlow_' not in c and '_cochmid_' not in c and '_cochwide_' not in c]

    coch_variants={}
    for fb_name,cfg in FILTERBANK_CONFIGS.items():
        n_ch=cfg['n_ch']
        # Variant 1: Channel RMS only
        coch_variants[f'{fb_name}_rms']=[c for c in merged.columns if f'{fb_name}_rms_' in c]
        # Variant 2: Band features
        coch_variants[f'{fb_name}_bands']=[c for c in merged.columns if f'_{fb_name}_band_' in c]
        # Variant 3: Spectral shape
        coch_variants[f'{fb_name}_spec']=[c for c in merged.columns if f'{fb_name}_spec_' in c or f'{fb_name}_mod_' in c or f'{fb_name}_coupling_' in c]

    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score

    all_variants={
        'Energy-30d': energy_cols,
        'Stat-24d': stat_cols,
        'Energy+Stat': energy_cols+stat_cols,
    }
    all_variants.update(coch_variants)
    # Fusion: best coch + energy
    all_variants['Energy+coch_low']=energy_cols+coch_variants.get('coch_low_rms',[])

    print(f"{'Variant':<30} {'dim':>5} {'kNN PR':>8} {'ROC':>8}")
    print("-"*55)
    for vname,vcols in all_variants.items():
        if len(vcols)==0: continue
        X=merged[vcols].values.astype(np.float32)
        s=StandardScaler(); X_s=s.fit_transform(X[all_idx])
        pca=PCA(n_components=min(50,len(vcols)),random_state=42); X_pca=pca.fit_transform(X_s)

        t1=time.time(); res=[]
        for tp in fold_passes:
            te=pass_arr==tp; tr=~te
            if te.sum()<2 or y_all[tr].sum()<1: continue
            Xtr,ytr=X_pca[tr],y_all[tr]; Xte,yte=X_pca[te],y_all[te]
            hb=len(np.unique(yte))>1
            knn=KNeighborsClassifier(n_neighbors=min(5,len(ytr)-1))
            knn.fit(Xtr,ytr); pk=knn.predict_proba(Xte)[:,1]
            res.append({'pr':average_precision_score(yte,pk),
                        'roc':roc_auc_score(yte,pk) if hb else np.nan})
        pr=np.mean([r['pr'] for r in res])
        roc=np.mean([r['roc'] for r in res if not np.isnan(r['roc'])])
        print(f"  {vname:<30} {len(vcols):>5} {pr:>8.4f} {roc:>8.4f}")

print("\nDone.")
