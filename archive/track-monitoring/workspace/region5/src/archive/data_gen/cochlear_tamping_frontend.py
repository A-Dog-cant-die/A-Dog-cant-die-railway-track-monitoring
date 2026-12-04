"""
Region 5 Cochlear Front-End — adapted for TAMPING detection.
Differences from Region 2:
  - Lower freq range (5-400 Hz): tamping affects track stiffness → low-freq vibration
  - Fewer channels (18): sufficient for broadband tamping signature
  - Per-WINDOW processing (not per-block): tamping affects long segments, fine granularity adds noise
  - Output: cochleogram channel energies + modulation stats (simple, biologically-motivated)

Pipeline: raw accel → GammaTone cochleogram → per-channel RMS → 54d features (18ch × 3 axes)
"""
import sys, os, time, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.signal import medfilt, decimate
from scipy.stats import skew
import scipy.io as sio
import h5py

sys.path.insert(0, str(Path("d:/RAILWAY/workspace/region5/src")))
from cochlear_features import design_filterbank, apply_filterbank

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path("d:/RAILWAY")
WORKSPACE = ROOT / "workspace/region5"
ACCEL_DIR = ROOT / "railwaydata/data_files/LRV4306/accelerometer_data"
GPS_DIR = ROOT / "railwaydata/data_files/LRV4306/gps_data"
GT_DIR = ROOT / "railwaydata/data_files/ground_truth_rail_layout_GPS"

# ── Adapted cochlear params for tamping ──
COCH_F_MIN, COCH_F_MAX, COCH_N_CH = 5, 400, 18  # Low-freq focus
COCH_FS = 2000  # Downsample accel to this before cochlear processing
R_EARTH, MAX_TRACK_DIST_M, MEDFILT_KERNEL = 6371000.0, 30.0, 11
AXES = ['x', 'y', 'z']

print(f"Cochlear front-end (tamping-adapted): {COCH_N_CH}ch, {COCH_F_MIN}-{COCH_F_MAX}Hz, fs={COCH_FS}Hz")

# ── Helpers ──
def haversine(lat1, lon1, lat2, lon2):
    phi1,phi2=np.radians(lat1),np.radians(lat2)
    dphi=np.radians(lat2-lat1); dlam=np.radians(lon2-lon1)
    a=np.sin(dphi/2)**2+np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R_EARTH*2*np.arctan2(np.sqrt(a),np.sqrt(1-a))

def load_mat(fp, is_gps=False):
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
        if i==0:
            d=haversine(lat_arr[i],lon_arr[i],track['lat'],track['lon']); li=int(np.argmin(d))
        else:
            lo=max(0,li-sw); hi=min(len(track['mileage']),li+sw)
            d=haversine(lat_arr[i],lon_arr[i],track['lat'][lo:hi],track['lon'][lo:hi]); li=lo+int(np.argmin(d))
        m[i]=track['mileage'][li]
    return m

def compute_cochlear_energy(segment, fs, filters):
    """Pass signal through GammaTone filterbank, return per-channel RMS energy + stats."""
    coch=apply_filterbank(segment- np.mean(segment), filters)
    # Half-wave rect + envelope (IHC stage)
    coch_rect=np.maximum(coch, 0)
    envelope=np.abs(hilbert(coch_rect, axis=0))
    # Per-channel features
    ch_rms=np.sqrt(np.mean(envelope**2, axis=0))
    ch_peak=np.max(envelope, axis=0)
    ch_crest=ch_peak/(ch_rms+1e-10)
    # Global: spectral centroid of cochleogram
    weights=ch_rms/(ch_rms.sum()+1e-10)
    f_centers=np.array([fc for fc in _filterbank_cf])  # populated during filter creation
    centroid=np.sum(f_centers*weights)
    spread=np.sqrt(np.sum(((f_centers-centroid)**2)*weights))
    # Modulation: envelope fluctuation
    env_sum=np.sum(envelope, axis=1)
    mod_depth=np.std(env_sum)/(np.mean(env_sum)+1e-10) if len(env_sum)>1 else 0
    return ch_rms, ch_peak, ch_crest, centroid, spread, mod_depth

from scipy.signal import hilbert

# ── Design filterbank once ──
print("Designing GammaTone filterbank...")
filters, f_centers = design_filterbank(COCH_F_MIN, COCH_F_MAX, COCH_N_CH, COCH_FS)
_filterbank_cf = f_centers  # global for centroid computation
print(f"  {len(filters)} filters, CF range: {f_centers[0]:.1f}-{f_centers[-1]:.1f} Hz")

# ── Build manifest ──
print("Building pass manifest...")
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

# ── Load existing windows ──
windows_df=pd.read_parquet(WORKSPACE/"data_processed/windows_region5.parquet")
print(f"Existing windows: {len(windows_df)}")

# ── Process ──
N_PASSES=min(150, len(valid_passes))
process_passes=valid_passes[:N_PASSES]
track=load_track(5)
all_coch_features=[]; n_failed=0; t0=time.time()

for pi,p in enumerate(process_passes):
    p_wins=windows_df[windows_df['pass_id']==p['pass_id']]
    if len(p_wins)==0: continue

    try:
        # Load & clean GPS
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

        # Load 3-axis accel
        axis_data={}
        for ai,ch in enumerate(sorted(p['channels'].keys())):
            axis_data[ai]=load_mat(p['channels'][ch],is_gps=False).flatten().astype(np.float64)
        min_len=min(len(v) for v in axis_data.values())

        # Map GPS time → accel index
        t_sec=(ts_g-ts_g[0])*86400.0; t_norm=t_sec/(t_sec[-1]+1e-10)
        vib_idx=np.clip((t_norm*(min_len-1)).astype(np.int64),0,min_len-1)
        sort_idx=np.argsort(mile_g); m_sorted=mile_g[sort_idx]; v_sorted=vib_idx[sort_idx]

        # For each window, extract accel segment → cochlear front-end
        for _,wr in p_wins.iterrows():
            ws,we=wr['window_start'],wr['window_end']
            feats={'pass_id':p['pass_id'],'center_pos':wr['center_pos']}

            for ai,aname in enumerate(AXES):
                v_data=axis_data.get(ai)
                if v_data is None:
                    for ch_i in range(COCH_N_CH): feats[f'{aname}_coch_ch{ch_i}']=0.0
                    for s in ['centroid','spread','mod_depth']: feats[f'{aname}_coch_{s}']=0.0
                    continue

                mask=(m_sorted>=ws)&(m_sorted<we)
                if mask.sum()<2:
                    for ch_i in range(COCH_N_CH): feats[f'{aname}_coch_ch{ch_i}']=0.0
                    for s in ['centroid','spread','mod_depth']: feats[f'{aname}_coch_{s}']=0.0
                else:
                    i0=max(0,int(v_sorted[mask].min())-10)
                    i1=min(len(v_data),int(v_sorted[mask].max())+10)
                    seg=v_data[i0:i1]
                    # Downsample for cochlear processing
                    ds_factor=max(1,6400//COCH_FS)
                    if len(seg)>ds_factor*10:
                        seg_ds=decimate(seg.astype(np.float64),ds_factor,fts='fir')
                    else:
                        seg_ds=seg
                    if len(seg_ds)>=64:
                        ch_rms,ch_peak,ch_crest,centroid,spread,mod_depth=\
                            compute_cochlear_energy(seg_ds,COCH_FS,filters)
                        for ch_i in range(COCH_N_CH):
                            feats[f'{aname}_coch_ch{ch_i}']=float(ch_rms[ch_i]) if ch_i<len(ch_rms) else 0.0
                        feats[f'{aname}_coch_centroid']=float(centroid)
                        feats[f'{aname}_coch_spread']=float(spread)
                        feats[f'{aname}_coch_mod_depth']=float(mod_depth)
                    else:
                        for ch_i in range(COCH_N_CH): feats[f'{aname}_coch_ch{ch_i}']=0.0
                        for s in ['centroid','spread','mod_depth']: feats[f'{aname}_coch_{s}']=0.0

            all_coch_features.append(feats)

    except Exception as e:
        n_failed+=1
        for _,wr in p_wins.iterrows():
            all_coch_features.append({'pass_id':p['pass_id'],'center_pos':wr['center_pos']})
        if n_failed<=3: print(f"  FAIL {p['pass_id']}: {e}")

    if (pi+1)%30==0:
        elapsed=time.time()-t0
        eta=elapsed/(pi+1)*(len(process_passes)-pi-1)
        print(f"  [{pi+1}/{N_PASSES}] {elapsed:.0f}s, ETA {eta:.0f}s, {len(all_coch_features)} features")

print(f"\nExtraction: {len(all_coch_features)} records, {n_failed} failed, {time.time()-t0:.0f}s")

# ── Build dataframe ──
coch_df=pd.DataFrame(all_coch_features)
coch_cols=[f'{a}_coch_ch{i}' for a in AXES for i in range(COCH_N_CH)]+\
          [f'{a}_coch_{s}' for a in AXES for s in ['centroid','spread','mod_depth']]
for col in coch_cols:
    if col not in coch_df.columns: coch_df[col]=0.0
    coch_df[col]=coch_df[col].fillna(0.0)
coch_df=coch_df[['pass_id','center_pos']+coch_cols]

print(f"Cochlear features: {len(coch_cols)}d ({COCH_N_CH}ch×3axes + 3stats×3axes)")
print(f"Shape: {coch_df.shape}")

# ── Merge with existing and evaluate ──
features_df=pd.read_parquet(WORKSPACE/"data_processed/features_region5_combined.parquet")
labels_df=pd.read_csv(WORKSPACE/"data_processed/labels_strict60_region5.csv")

merged=features_df.merge(coch_df,on=['pass_id','center_pos'],how='inner')
print(f"Merged: {len(merged)} windows (inner join)")

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

# Tamping labels
labels_df['_key']=labels_df['pass_id']+'_'+labels_df['center_pos'].round(1).astype(str)
merged['_key']=merged['pass_id']+'_'+merged['center_pos'].round(1).astype(str)
key2idx={k:i for i,k in enumerate(merged['_key'].values)}

tgt=labels_df[labels_df['maintenance_type'].str.contains('tamping',na=False)]
pos_set=set(tgt['_key'])&set(key2idx.keys())
pos_idx=np.array([key2idx[k] for k in pos_set],dtype=int)
all_keys=list(merged['_key']); rng=np.random.RandomState(42)
neg_pool=[k for k in all_keys if k not in pos_set]
NEG=10000
neg_idx=np.array([key2idx[neg_pool[i]] for i in rng.choice(len(neg_pool),NEG,replace=False)],dtype=int)

all_idx=np.concatenate([pos_idx,neg_idx])
y_all=np.array([1]*len(pos_idx)+[0]*len(neg_idx))
pass_arr=merged['pass_id'].values[all_idx]
pos_per_pass={p:int(y_all[pass_arr==p].sum()) for p in np.unique(pass_arr)}
fold_passes=sorted([p for p,c in pos_per_pass.items() if c>=5],key=lambda p:-pos_per_pass[p])[:35]

print(f"\n{'='*60}")
print("EVALUATION: Cochlear front-end vs Energy vs Statistical")
print(f"Positives: {len(pos_idx)}, Negatives: {NEG}, Folds: {len(fold_passes)}")
print(f"{'='*60}")

energy_cols=[c for c in merged.columns if c.startswith('b')]
stat_cols=[c for c in merged.columns if any(c.endswith(s) for s in
    ['rms','std','mean','skew','peak','crest_factor','clearance_factor','impulse_factor'])
    and not c.startswith('b') and not c.startswith('x_coch') and not c.startswith('y_coch') and not c.startswith('z_coch')]

feature_sets={
    'Energy-30d': energy_cols,
    'Stat-24d': stat_cols,
    'Cochlear-63d': coch_cols,  # 18*3 + 3*3
    'Energy+Coch': energy_cols+coch_cols,
}

for fname,fcols in feature_sets.items():
    X=merged[fcols].values.astype(np.float32)
    scaler=StandardScaler(); X_s=scaler.fit_transform(X[all_idx])
    pca=PCA(n_components=min(50,len(fcols)),random_state=42); X_pca=pca.fit_transform(X_s)

    res=[]; t1=time.time()
    for tp in fold_passes:
        te=pass_arr==tp; tr=~te
        if te.sum()<2 or y_all[tr].sum()<1: continue
        Xtr,ytr=X_pca[tr],y_all[tr]; Xte,yte=X_pca[te],y_all[te]
        hb=len(np.unique(yte))>1

        knn=KNeighborsClassifier(n_neighbors=min(5,len(ytr)-1))
        knn.fit(Xtr,ytr); pk=knn.predict_proba(Xte)[:,1]
        res.append({'pr':average_precision_score(yte,pk),
                    'roc':roc_auc_score(yte,pk) if hb else np.nan})

    pr_mean=np.mean([r['pr'] for r in res])
    roc_mean=np.mean([r['roc'] for r in res if not np.isnan(r['roc'])])
    print(f"  {fname:<20} kNN PR={pr_mean:.4f}  ROC={roc_mean:.4f}  ({time.time()-t1:.0f}s)")

# Save
merged.to_parquet(WORKSPACE/"data_processed/features_region5_cochlear_tamping.parquet")
print(f"\nSaved: features_region5_cochlear_tamping.parquet")
