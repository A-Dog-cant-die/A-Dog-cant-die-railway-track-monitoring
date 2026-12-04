"""
Region 5 Cochlear Front-End Pipeline — replicates Region 2 cochlear_feature_extraction.py.
Per-block (25m) GammaTone cochleogram → window aggregation (250m) → 384d summary features.

Approach: reprocess raw data for each pass, extract per-block cochlear features,
then aggregate to 250m windows matching existing window definitions.
"""
import sys, os, time, json, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import medfilt
import scipy.io as sio
import h5py

sys.path.insert(0, str(Path("d:/RAILWAY/workspace/region5/src")))
from cochlear_features import compute_cochlear_features, COCHLEAR_FEATURE_NAMES, N_COCHLEAR_FEATURES

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = Path("d:/RAILWAY")
WORKSPACE = ROOT / "workspace/region5"
ACCEL_DIR = ROOT / "railwaydata/data_files/LRV4306/accelerometer_data"
GPS_DIR = ROOT / "railwaydata/data_files/LRV4306/gps_data"
GT_DIR = ROOT / "railwaydata/data_files/ground_truth_rail_layout_GPS"

# ── Parameters (matched to Region 2 cochlear pipeline) ──
FS = 6400
BLOCK_M = 25
WINDOW_M = 250
SLIDING_STEP_M = 25
MEDFILT_KERNEL = 11
MAX_TRACK_DIST_M = 30.0
R_EARTH = 6371000.0
AXES = ['x', 'y', 'z']

# Cochlear model params (same as Region 2)
COCH_F_MIN = 20
COCH_F_MAX = 3000
COCH_N_CHANNELS = 36

N_BLOCKS_PER_WINDOW = WINDOW_M // BLOCK_M  # 10
# Summary: mean, std, max, median per feature → 4 stats
N_SUMMARY_STATS = 4
SUMMARY_DIM = N_COCHLEAR_FEATURES * 3 * N_SUMMARY_STATS  # 32*3*4 = 384

print(f"Cochlear front-end: {COCH_N_CHANNELS}ch GammaTone {COCH_F_MIN}-{COCH_F_MAX}Hz")
print(f"Per-axis features: {N_COCHLEAR_FEATURES}")
print(f"Window summary dim: {N_COCHLEAR_FEATURES} × 3 axes × {N_SUMMARY_STATS} stats = {SUMMARY_DIM}")

# ── Paths ──
OUT_DIR = WORKSPACE / "data_processed/features_cochlear"
for d in [OUT_DIR / "per_block", OUT_DIR / "windows", OUT_DIR / "stats"]:
    d.mkdir(parents=True, exist_ok=True)

# ── Helpers ──
def haversine(lat1, lon1, lat2, lon2):
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi=np.radians(lat2-lat1); dlam=np.radians(lon2-lon1)
    a=np.sin(dphi/2)**2+np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R_EARTH*2*np.arctan2(np.sqrt(a),np.sqrt(1-a))

def load_mat(fp, is_gps=False):
    key = 'save_var_gps' if is_gps else 'save_var'
    alt = 'save_var' if is_gps else 'save_var_gps'
    try:
        d = sio.loadmat(str(fp)).get(key)
        if d is None: d = sio.loadmat(str(fp)).get(alt)
        return d
    except NotImplementedError:
        with h5py.File(str(fp), 'r') as f:
            d = f.get(key)
            if d is None: d = f.get(alt)
            return d[:]

def load_track(region=5):
    gt = pd.read_csv(GT_DIR / f"region{region}_inbound.csv", header=None)
    return {'mileage': gt[0].values.astype(np.float64),
            'lat': gt[1].values.astype(np.float64),
            'lon': gt[2].values.astype(np.float64)}

def gps_to_mileage(lat_arr, lon_arr, track):
    n=len(lat_arr); m=np.zeros(n); sw=200; li=0
    for i in range(n):
        if i==0:
            d=haversine(lat_arr[i],lon_arr[i],track['lat'],track['lon']); li=int(np.argmin(d))
        else:
            lo=max(0,li-sw); hi=min(len(track['mileage']),li+sw)
            d=haversine(lat_arr[i],lon_arr[i],track['lat'][lo:hi],track['lon'][lo:hi]); li=lo+int(np.argmin(d))
        m[i]=track['mileage'][li]
    return m

# ── Build Region 5 pass manifest ──
print("\nBuilding pass manifest...")
accel_files = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
for f in sorted(os.listdir(ACCEL_DIR)):
    if not f.endswith('.mat'): continue
    parts = f.replace('.mat','').split('_')
    if len(parts) >= 7 and parts[4] == '5':
        accel_files[(parts[1], parts[2])][parts[3]][parts[5]][int(parts[6])] = str(ACCEL_DIR / f)

gps_files = defaultdict(dict)
for f in sorted(os.listdir(GPS_DIR)):
    if not f.endswith('.mat'): continue
    parts = f.replace('.mat','').replace('gps','').split('_')
    if len(parts) >= 6 and parts[4] == '5':
        gps_files[(parts[1], parts[2])][parts[5]] = str(GPS_DIR / f)

# Build pass list
valid_passes = []
for (date_str, dp), groups in sorted(accel_files.items()):
    for grp, directions in groups.items():
        for direction, channels in directions.items():
            gps_path = gps_files.get((date_str, dp), {}).get(direction)
            if gps_path and len(channels) >= 3:
                valid_passes.append({
                    'pass_id': f'{date_str}_{dp}_{grp}_{direction}',
                    'gps_path': gps_path,
                    'channels': dict(sorted(channels.items())[:3]),
                })

print(f"Valid passes: {len(valid_passes)}")

# ── Limit for quick validation ──
N_PASSES = min(150, len(valid_passes))
process_passes = valid_passes[:N_PASSES]
print(f"Processing {N_PASSES} passes for validation")

# ── Main pipeline ──
track = load_track(5)
all_window_rows = []
per_pass_stats = {}
n_failed = 0
t_total = time.time()

for pi, p in enumerate(process_passes):
    t0 = time.time()
    try:
        # ── Load & clean GPS (same as Region 2 pipeline) ──
        gps = load_mat(p['gps_path'], is_gps=True)
        lon = gps[:,0].astype(np.float64); lat = gps[:,1].astype(np.float64)
        ts_d = gps[:,4].astype(np.float64)
        v = ~(np.isnan(lat)|np.isnan(lon)|np.isnan(ts_d))
        lat, lon, ts_d = lat[v], lon[v], ts_d[v]
        _, u = np.unique(np.column_stack([lat,lon,ts_d]), axis=0, return_index=True)
        u.sort(); lat, lon, ts_d = lat[u], lon[u], ts_d[u]
        if len(lat) > 1:
            ds = np.array([haversine(lat[j-1],lon[j-1],lat[j],lon[j]) for j in range(1,len(lat))])
            jumps = np.where(ds > 100)[0]
            if len(jumps) > 0:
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
        if len(hav)>=MEDFILT_KERNEL: hav=medfilt(hav, MEDFILT_KERNEL)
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

        gs=int(np.floor(mile_g.min())); ge=int(np.ceil(mile_g.max()))
        grid=np.arange(gs,ge+1,1,dtype=np.float64)
        n_blocks=len(grid)//BLOCK_M

        # ── Load 3-axis accel ──
        axis_raw={}
        for ai,ch in enumerate(sorted(p['channels'].keys())):
            axis_raw[ai]=load_mat(p['channels'][ch],is_gps=False).flatten().astype(np.float64)
        min_len=min(len(v) for v in axis_raw.values())

        # Map GPS time → accel index
        t_sec=(ts_g-ts_g[0])*86400.0; t_norm=t_sec/(t_sec[-1]+1e-10)
        vib_idx=np.clip((t_norm*(min_len-1)).astype(np.int64),0,min_len-1)
        _,um=np.unique(mile_g,return_index=True)
        m_u=mile_g[um]; v_u=vib_idx[um]
        if len(m_u)<4: raise ValueError("too few unique mileages")

        # Interpolate accel indices to 1m grid
        vag_cache={}
        accel_grid={}
        for ai in range(3):
            v_data=axis_raw[ai]
            vi=interp1d(m_u,v_u.astype(float),kind='linear',bounds_error=False,fill_value='extrapolate')
            vag=np.clip(vi(grid),0,len(v_data)-1).astype(int)
            vag_cache[ai]=vag
            ag=np.zeros(len(grid))
            for gi,idx in enumerate(vag):
                lo=max(0,idx-2); hi=min(len(v_data),idx+3)
                ag[gi]=np.mean(v_data[lo:hi])
            accel_grid[ai]=ag

        # ── Per-block cochlear features ──
        block_feats=[]
        for b in range(n_blocks):
            lo=b*BLOCK_M; hi=min(lo+BLOCK_M,len(grid))
            mid=grid[lo]+BLOCK_M/2
            blk={'block_idx':b,'pass_id':p['pass_id'],'position_m':float(mid),
                 'start_pos':float(grid[lo]),'end_pos':float(grid[min(hi-1,len(grid)-1)])}

            for ai,aname in enumerate(AXES):
                vag=vag_cache[ai]
                i0=int(vag[lo]); i1=int(vag[min(hi-1,len(grid)-1)])
                i0,i1=min(i0,i1),max(i0,i1)
                raw_seg=axis_raw[ai][i0:i1+1]

                if len(raw_seg)>=64:
                    feats=compute_cochlear_features(raw_seg,fs=FS,
                        f_min=COCH_F_MIN,f_max=COCH_F_MAX,n_channels=COCH_N_CHANNELS)
                else:
                    feats=compute_cochlear_features(np.zeros(100),fs=FS,
                        f_min=COCH_F_MIN,f_max=COCH_F_MAX,n_channels=COCH_N_CHANNELS)
                    for k in feats:
                        if isinstance(feats[k],float): feats[k]=0.0

                for fn,fval in feats.items():
                    if fn not in ('n_samples','low_samples'):
                        blk[f'{aname}_{fn}']=float(fval) if not np.isnan(float(fval)) and not np.isinf(float(fval)) else 0.0

                blk[f'{aname}_n_samples']=len(raw_seg)

            block_feats.append(blk)

        # Save per-block
        pd.DataFrame(block_feats).to_csv(OUT_DIR/"per_block"/f"{p['pass_id']}_blocks.csv",index=False)

        # ── Window aggregation (250m) ──
        n_blk_win=N_BLOCKS_PER_WINDOW  # 10
        step_blk=SLIDING_STEP_M//BLOCK_M  # 1 (25m step)
        for w_start in range(0,n_blocks-n_blk_win+1,step_blk):
            w_end=w_start+n_blk_win
            win_feats=block_feats[w_start:w_end]

            wrow={
                'window_id':f"{p['pass_id']}_coch_{WINDOW_M:04d}_{w_start:04d}",
                'pass_id':p['pass_id'],'window_size':WINDOW_M,
                'start_pos':win_feats[0]['start_pos'],
                'end_pos':win_feats[-1]['end_pos'],
                'center_pos':float((win_feats[0]['position_m']+win_feats[-1]['position_m'])/2),
                'n_blocks':n_blk_win,
            }

            # Summary: mean, std, max, median per feature across blocks
            summary_parts=[]
            for fn in COCHLEAR_FEATURE_NAMES:
                for aname in AXES:
                    vals=[float(bf.get(f'{aname}_{fn}',0.0)) for bf in win_feats]
                    summary_parts.extend([np.mean(vals),np.std(vals),np.max(vals),np.median(vals)])
            wrow['feature_vector_summary']=np.array(summary_parts,dtype=np.float32)
            wrow['summary_dim']=len(summary_parts)
            all_window_rows.append(wrow)

        elapsed=time.time()-t0
        if (pi+1)%20==0:
            eta=(sum(1 for _ in [None]) or 1)  # placeholder
            n_done=sum(1 for w in all_window_rows if w['pass_id']==p['pass_id'])
            print(f"  [{pi+1}/{N_PASSES}] {p['pass_id']} blocks={n_blocks} wins={n_done} ({elapsed:.0f}s)")

        # Per-pass stats
        pp={}
        for fn in COCHLEAR_FEATURE_NAMES:
            for aname in AXES:
                vals=[bf.get(f'{aname}_{fn}',0) for bf in block_feats]
                pp[f'{aname}_{fn}_mean']=float(np.mean(vals))
                pp[f'{aname}_{fn}_std']=float(np.std(vals))
        per_pass_stats[p['pass_id']]=pp

    except Exception as e:
        n_failed+=1
        print(f"  [{pi+1}/{N_PASSES}] {p['pass_id']} FAILED: {e}")

# ── Save window features ──
print(f"\nTotal: {len(all_window_rows)} cochlear windows, {n_failed} failed passes, {time.time()-t_total:.0f}s")

if all_window_rows:
    summ_arr=np.stack([r['feature_vector_summary'] for r in all_window_rows])
    meta_cols=['window_id','pass_id','window_size','start_pos','end_pos','center_pos','n_blocks','summary_dim']
    df_meta=pd.DataFrame([{k:v for k,v in r.items() if k in meta_cols} for r in all_window_rows])

    np.savez_compressed(OUT_DIR/"windows/feature_vectors_summary.npz",vectors=summ_arr)
    df_meta.to_csv(OUT_DIR/"windows/features_windows_meta.csv",index=False)
    print(f"Saved: {len(df_meta)} windows, summary_dim={summ_arr.shape[1]}")

# Per-pass stats
with open(OUT_DIR/"stats/per_pass_cochlear_stats.json",'w') as f:
    json.dump(per_pass_stats,f,indent=2,default=str)

# ── Match with existing windows and evaluate ──
print(f"\n{'='*60}")
print("MATCHING COCHLEAR WINDOWS → EXISTING LABELS")
print(f"{'='*60}")

existing_windows=pd.read_parquet(WORKSPACE/"data_processed/windows_region5.parquet")
features_energy=pd.read_parquet(WORKSPACE/"data_processed/features_region5_energy.parquet")
labels_df=pd.read_csv(WORKSPACE/"data_processed/labels_strict60_region5.csv")

# Match cochlear windows to existing windows by pass_id + center_pos proximity
coch_meta=df_meta.copy()
# Find nearest existing window center_pos for each cochlear window
matched_energy=[]; matched_coch=[]; matched_labels=[]
for _, crow in coch_meta.iterrows():
    pid=crow['pass_id']; cpos=crow['center_pos']
    # Find matching energy feature
    e_match=features_energy[(features_energy['pass_id']==pid)&
        (abs(features_energy['center_pos']-cpos)<=15)]
    if len(e_match)==0: continue
    e_idx=e_match.index[0]
    # Get energy features
    e_cols=[c for c in features_energy.columns if c.startswith('b')]
    e_vec=features_energy.iloc[e_idx][e_cols].values
    # Get label
    l_match=labels_df[(labels_df['pass_id']==pid)&
        (abs(labels_df['center_pos']-cpos)<=15)]
    label=1 if (len(l_match)>0 and 'tamping' in str(l_match.iloc[0]['maintenance_type'])) else 0
    matched_energy.append(e_vec)
    matched_coch.append(crow['feature_vector_summary'][:SUMMARY_DIM] if hasattr(crow['feature_vector_summary'],'__len__') else np.zeros(SUMMARY_DIM))
    matched_labels.append(label)

# Actually use array directly
matched_energy=np.array(matched_energy)
matched_coch=summ_arr[[i for i,r in enumerate(all_window_rows) if any(
    (features_energy['pass_id']==r['pass_id'])&
    (abs(features_energy['center_pos']-r['center_pos'])<=15))]][:,:SUMMARY_DIM]

print(f"Matched windows: {len(matched_labels)}")
print(f"Tamping positives: {sum(matched_labels)}")

if len(matched_coch)>10 and sum(matched_labels)>3:
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score

    # Simple evaluation: 80/20 split by pass
    unique_pids=np.unique([r['pass_id'] for i,r in enumerate(all_window_rows)
        if any((features_energy['pass_id']==r['pass_id'])&
        (abs(features_energy['center_pos']-r['center_pos'])<=15))])
    n_pids=len(unique_pids)
    split=int(n_pids*0.8)
    train_pids=set(unique_pids[:split])
    test_pids=set(unique_pids[split:])

    train_idx=[i for i,r in enumerate(all_window_rows) if r['pass_id'] in train_pids
        and any((features_energy['pass_id']==r['pass_id'])&(abs(features_energy['center_pos']-r['center_pos'])<=15))]
    test_idx=[i for i,r in enumerate(all_window_rows) if r['pass_id'] in test_pids
        and any((features_energy['pass_id']==r['pass_id'])&(abs(features_energy['center_pos']-r['center_pos'])<=15))]

    print(f"Train passes: {len(train_pids)}, Test passes: {len(test_pids)}")
    print(f"Train windows: {len(train_idx)}, Test windows: {len(test_idx)}")

    # Cochlear features
    Xc_tr=summ_arr[train_idx][:,:SUMMARY_DIM]; Xc_te=summ_arr[test_idx][:,:SUMMARY_DIM]
    # Energy features
    e_cols=[c for c in features_energy.columns if c.startswith('b')]
    matched_energy_full=[]
    for idx_list in [train_idx,test_idx]:
        e_vals=[]
        for i in idx_list:
            r=all_window_rows[i]
            em=features_energy[(features_energy['pass_id']==r['pass_id'])&
                (abs(features_energy['center_pos']-r['center_pos'])<=15)]
            if len(em)>0: e_vals.append(em.iloc[0][e_cols].values)
            else: e_vals.append(np.zeros(len(e_cols)))
        matched_energy_full.append(np.array(e_vals))
    Xe_tr,Xe_te=matched_energy_full

    y_tr=np.array([1 if any((labels_df['pass_id']==all_window_rows[i]['pass_id'])&
        (abs(labels_df['center_pos']-all_window_rows[i]['center_pos'])<=15)&
        (labels_df['maintenance_type'].str.contains('tamping',na=False))) else 0 for i in train_idx])
    y_te=np.array([1 if any((labels_df['pass_id']==all_window_rows[i]['pass_id'])&
        (abs(labels_df['center_pos']-all_window_rows[i]['center_pos'])<=15)&
        (labels_df['maintenance_type'].str.contains('tamping',na=False))) else 0 for i in test_idx])

    print(f"y_train: {y_tr.sum()}+/{len(y_tr)}, y_test: {y_te.sum()}+/{len(y_te)}")

    # Evaluate
    for name,X_tr,X_te in [('Energy-30d',Xe_tr,Xe_te),('Cochlear-384d',Xc_tr,Xc_te)]:
        scaler=StandardScaler(); Xs_tr=scaler.fit_transform(X_tr); Xs_te=scaler.transform(X_te)
        knn=KNeighborsClassifier(n_neighbors=min(5,len(y_tr)-1))
        knn.fit(Xs_tr,y_tr); pk=knn.predict_proba(Xs_te)[:,1]
        pr=average_precision_score(y_te,pk)
        roc=roc_auc_score(y_te,pk) if len(np.unique(y_te))>1 else np.nan
        print(f"  {name}: kNN PR-AUC={pr:.4f}, ROC-AUC={roc}")

    print(f"\nDONE. Cochlear features saved to {OUT_DIR}")

print(f"\nTotal time: {time.time()-t_total:.0f}s")
