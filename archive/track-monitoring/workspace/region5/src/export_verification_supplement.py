"""
核验补充材料生成器：方向字典 + 逐趟 GPS 来源清单。

背景：另一台电脑上的核验指出 4 个未确认点——
  ① 研究任务是"走廊级维修关联"还是"方向特定轨道状态"；
  ② 原始文件名的方向码 '1'/'2' 的物理映射（方向字典）；
  ③ 逐趟 GPS 来源清单（同方向匹配 vs 跨方向回退）；
  ④ 正式 train/val/test 划分。

本脚本从原始文件名 + 地面真值轨道文件直接生成 ①②③ 的机器可复现证据，
④ 的结论（LOPO 运行时按 pass_id 生成折、事件级嵌套划分结构上不可行）写入说明文档。

输出（写入 experiments/verification_supplement/）：
  - direction_dictionary.csv      方向码 1/2 ↔ inbound/outbound + 证据
  - pass_gps_source.csv           583 个 accel 趟车条目 → 所用 GPS 文件 + 同/跨方向
  - track_geometry_summary.csv     inbound vs outbound 轨道几何（证明是同一轨道）
"""
import os, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ACC = Path('d:/RAILWAY/railwaydata/data_files/LRV4306/accelerometer_data')
GPS = Path('d:/RAILWAY/railwaydata/data_files/LRV4306/gps_data')
GT = Path('d:/RAILWAY/railwaydata/data_files/ground_truth_rail_layout_GPS')
OUT = Path('d:/RAILWAY/workspace/region5/experiments/verification_supplement')
OUT.mkdir(parents=True, exist_ok=True)

R_EARTH = 6371000.0

def haversine(lat1, lon1, lat2, lon2):
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1); dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R_EARTH * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))

def parse_accel(f):
    p = f.replace('.mat', '').split('_')
    return p if len(p) >= 7 else None

def parse_gps(f):
    p = f.replace('.mat', '').replace('gps', '').split('_')
    return p if len(p) >= 6 else None

# ── 方向字典：从 GPS 轨迹纬度走向判定 ─────────────────────────────
# inbound 轨道：mileage 0(南,lat~40.3656) → 5670(北,lat~40.4070)，即南→北
# outbound 轨道：mileage 0(北,lat~40.4070) → 5670(南,lat~40.3656)，即北→南
ib = pd.read_csv(GT / 'region5_inbound.csv', header=None)
ob = pd.read_csv(GT / 'region5_outbound.csv', header=None)
ib_lat_start, ib_lat_end = float(ib.iloc[0][1]), float(ib.iloc[-1][1])
ob_lat_start, ob_lat_end = float(ob.iloc[0][1]), float(ob.iloc[-1][1])

# 用 scipy 读 GPS 判定每个方向码的走向（取每个方向码第一个样本文件）
import scipy.io as sio
def load_gps(fp):
    m = sio.loadmat(str(fp)); d = m.get('save_var_gps')
    if d is None: d = m.get('save_var')
    return d

gps_by_dir = {}
for f in sorted(os.listdir(GPS)):
    p = parse_gps(f)
    if p and p[4] == '5':
        gps_by_dir.setdefault(p[5], GPS / f)

dir_dict_rows = []
for code in ['1', '2']:
    fp = gps_by_dir[code]
    d = load_gps(fp)
    lat = np.asarray(d[:, 1], float); lon = np.asarray(d[:, 0], float)
    v = ~(np.isnan(lat) | np.isnan(lon)); lat = lat[v]; lon = lon[v]
    going_north = lat[-1] > lat[0]
    mapping = 'inbound' if going_north else 'outbound'   # 南→北=inbound
    dir_dict_rows.append({
        'direction_code': code, 'physical_direction': mapping,
        'gps_lat_first': round(float(lat[0]), 5), 'gps_lat_last': round(float(lat[-1]), 5),
        'evidence_file': fp.name,
    })
dir_dict = pd.DataFrame(dir_dict_rows)
dir_dict.to_csv(OUT / 'direction_dictionary.csv', index=False, encoding='utf-8-sig')
print('direction_dictionary.csv:'); print(dir_dict.to_string(index=False)); print()

# ── 逐趟 GPS 来源清单 ─────────────────────────────────────────────
# 复刻 repro_pipeline_region5.py 的匹配逻辑：先同方向，再跨方向回退
accel_passes = {}
for f in sorted(os.listdir(ACC)):
    p = parse_accel(f)
    if p and p[4] == '5':
        date_str, dp, grp, direction, ch = p[1], p[2], p[3], p[5], int(p[6])
        pid = f'{date_str}_{dp}_{grp}_{direction}'
        accel_passes.setdefault(pid, {'date': date_str, 'dp': dp, 'grp': grp,
                                      'direction': direction, 'n_channels': 0})
        accel_passes[pid]['n_channels'] += 1

gps_map = {}
for f in sorted(os.listdir(GPS)):
    p = parse_gps(f)
    if p and p[4] == '5':
        gps_map.setdefault((p[1], p[2]), {})[p[5]] = f

rows = []
for pid, info in sorted(accel_passes.items()):
    g = gps_map.get((info['date'], info['dp']), {})
    if info['direction'] in g:
        src, kind = g[info['direction']], 'same_direction'
    elif g:
        src, kind = list(g.values())[0], 'cross_direction_fallback'
    else:
        src, kind = '', 'no_gps'
    rows.append({'pass_id': pid, 'date': info['date'], 'daily_pass': info['dp'],
                 'group': info['grp'], 'direction_code': info['direction'],
                 'n_accel_channels': info['n_channels'],
                 'gps_file': src, 'gps_match_type': kind})
pass_df = pd.DataFrame(rows)
pass_df.to_csv(OUT / 'pass_gps_source.csv', index=False, encoding='utf-8-sig')
print('pass_gps_source.csv: 共', len(pass_df), '趟车条目')
print('  GPS 匹配类型分布:', pass_df['gps_match_type'].value_counts().to_dict())
print('  方向码分布:', pass_df['direction_code'].value_counts().to_dict())
print()

# ── 轨道几何（证明 inbound≈outbound 同一物理轨道）──────────────────
ibp = np.radians(ib[[1, 2]].values); obp = np.radians(ob[[1, 2]].values)
tree = cKDTree(obp)
d, _ = tree.query(ibp)
geom = pd.DataFrame([{
    'metric': 'inbound_vs_outbound_lateral_distance_m',
    'median': round(float(np.median(d)) * R_EARTH, 1),
    'mean': round(float(np.mean(d)) * R_EARTH, 1),
    'max': round(float(np.max(d)) * R_EARTH, 1),
    'max_track_dist_threshold_m': 30.0,
    'inbound_mileage_range_m': f'{float(ib[0].min()):.0f}-{float(ib[0].max()):.0f}',
    'outbound_mileage_range_m': f'{float(ob[0].min()):.0f}-{float(ob[0].max()):.0f}',
}])
geom.to_csv(OUT / 'track_geometry_summary.csv', index=False, encoding='utf-8-sig')
print('track_geometry_summary.csv:'); print(geom.to_string(index=False))
print()

# ── 正式划分：冻结协议 LOPO 25 折分配（top-25 正例趟车）────────────
# 复刻 eval_noise_module.lopo_eval 的折选择：
#   ppp = 每趟车正例数；fold_passes = ppp>=5 的趟车按正例数降序取前 25
WS = Path('d:/RAILWAY/workspace/region5')
feat = pd.read_parquet(WS / 'data_processed/features_region5_cochlear_v3.parquet',
                       columns=['pass_id', 'center_pos'])
labels = pd.read_csv(WS / 'data_processed/labels_strict60_region5.csv')
tgt = labels[labels['maintenance_type'].str.contains('tamping', na=False)]
feat_keys = set(zip(feat['pass_id'].values, feat['center_pos'].round(1).values))
tgt_keys = set(zip(tgt['pass_id'].values, tgt['center_pos'].round(1).values))
pos_keys = feat_keys & tgt_keys
from collections import Counter
ppp = Counter(p for p, _ in pos_keys)
fold_passes = sorted([p for p, c in ppp.items() if c >= 5], key=lambda p: -ppp[p])[:25]
fold_rows = [{'fold': i + 1, 'holdout_pass_id': p, 'positive_windows': ppp[p]}
             for i, p in enumerate(fold_passes)]
fold_df = pd.DataFrame(fold_rows)
fold_df.to_csv(OUT / 'lopo_folds.csv', index=False, encoding='utf-8-sig')
print('lopo_folds.csv: 25 折（top-25 正例趟车）')
print('  折数', len(fold_df), ' 正例窗口总数', int(fold_df['positive_windows'].sum()),
      ' 最少正例/折', int(fold_df['positive_windows'].min()))
print()
print('完成。输出目录:', OUT)
