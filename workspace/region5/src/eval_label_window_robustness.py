"""
步骤 8b：标签时间窗鲁棒性 —— strict30/60/90 天

背景：strict60 的 "60" 是【天】（TIME_WINDOW_DAYS=60，源 repro_pipeline_region5.py），
     不是米。本脚本按同一匹配逻辑（空间走廊重叠 + |维护日期-通过日期| ≤ T 天）重打标签，
     T ∈ {30, 60, 90}，验证模型对"多紧才算临近维护"的敏感度。

协议：与冻结协议一致（25-fold LOPO + 全负 + XGBoost(n=300/d6/lr0.1) + 逐折 StandardScaler）。

自检：T=60 重打标签必须与冻结 labels_strict60_region5.csv 完全一致（行数 + tamping 数）。
     不一致 → 重实现有 bug，立即停止。

用法：
  python eval_label_window_robustness.py --labels-only   # 只重打标签+自检（秒级）
  python eval_label_window_robustness.py                 # 重打标签 + 跑三档 LOPO

输出：results/label_window_robustness.json
"""
import sys, os, time, warnings, json
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path('d:/RAILWAY/workspace/region5/src')))
from noise_module import cochlear_cols
from eval_noise_module import build_labels, lopo_eval

WS = Path('d:/RAILWAY/workspace/region5')
RES = WS / 'experiments/results'
EVENTS_CSV = Path('d:/RAILWAY/workspace/_legacy/outputs/events_with_precise_mileage.csv')
SPATIAL_TOL_M = 75
LABEL_COLS = ['pass_id', 'center_pos', 'work_family', 'maintenance_type',
              'matched_event_id', 'maintenance_date']

def derive_labels(T):
    """重跑标签匹配（与 repro_pipeline_region5.py Step 3 完全一致的逻辑）。"""
    windows = pd.read_parquet(WS / 'data_processed/windows_region5.parquet')
    events = pd.read_csv(EVENTS_CSV, encoding='utf-8-sig')
    r5 = events[events['candidate_region_from_geocode'].astype(str).str.contains('5', na=False)]

    # 只保留有里程起点 + 有日期的有效事件（对应原代码 continue 分支）
    mile_a = r5['endpoint_a_nearest_mileage_m'].values.astype(float)
    mile_b = r5['endpoint_b_nearest_mileage_m'].values.astype(float)
    dates = pd.to_datetime(r5['start_date_dt']).values
    valid = ~np.isnan(mile_a) & ~pd.isna(r5['start_date_dt']).values
    mile_a, mile_b, dates = mile_a[valid], mile_b[valid], dates[valid]
    r5 = r5[valid].reset_index(drop=True)

    has_b = ~np.isnan(mile_b)
    mile_min = np.where(has_b, np.minimum(mile_a, mile_b) - SPATIAL_TOL_M, mile_a - SPATIAL_TOL_M)
    mile_max = np.where(has_b, np.maximum(mile_a, mile_b) + SPATIAL_TOL_M, mile_a + SPATIAL_TOL_M)

    w_start = windows['window_start'].values.astype(float)
    w_end = windows['window_end'].values.astype(float)
    w_dates = pd.to_datetime(windows['date_str'], format='%Y%m%d').values

    # days_diff (W,E) + spatial overlap (W,E)
    days = np.abs((w_dates[:, None] - dates[None, :]).astype('timedelta64[D]').astype(int))
    spatial = (w_start[:, None] <= mile_max[None, :]) & (w_end[:, None] >= mile_min[None, :])

    match = spatial & (days <= T)
    any_match = match.any(axis=1)
    first = np.argmax(match, axis=1)   # 每窗口第一个匹配事件（对应 drop_duplicates 保留首个）

    sub = windows[any_match].reset_index(drop=True)
    ev_idx = first[any_match]
    sub['matched_event_id'] = r5['event_id'].values[ev_idx]
    sub['maintenance_type'] = r5['maintenance_type_set'].values[ev_idx]
    sub['work_family'] = r5['work_family'].values[ev_idx]
    sub['maintenance_date'] = dates[ev_idx].astype('datetime64[D]').astype(str)
    return sub[LABEL_COLS].copy()

def self_check(labels60):
    frozen = pd.read_csv(WS / 'data_processed/labels_strict60_region5.csv')
    print(f"[自检] T=60 重打 {len(labels60)} 行 vs 冻结 {len(frozen)} 行", flush=True)
    if len(labels60) != len(frozen):
        print("  ❌ 行数不一致！重实现有 bug，停止。", flush=True)
        return False
    t60 = labels60[labels60['maintenance_type'].str.contains('tamping', na=False)]
    tf = frozen[frozen['maintenance_type'].str.contains('tamping', na=False)]
    print(f"[自检] tamping 重打 {len(t60)} vs 冻结 {len(tf)}", flush=True)
    if len(t60) != len(tf):
        print("  ❌ tamping 数不一致！停止。", flush=True)
        return False
    # 集合级比对（pass_id, center_pos, maintenance_type）
    a = set(zip(t60['pass_id'], t60['center_pos'].round(1), t60['maintenance_type']))
    b = set(zip(tf['pass_id'], tf['center_pos'].round(1), tf['maintenance_type']))
    if a != b:
        print(f"  ❌ 集合不一致：重打独有 {len(a-b)}，冻结独有 {len(b-a)}", flush=True)
        return False
    print("  ✅ 自检通过：重打与冻结完全一致。", flush=True)
    return True

if __name__ == '__main__':
    RES.mkdir(parents=True, exist_ok=True)
    labels_only = '--labels-only' in sys.argv

    labels = {}
    for T in [30, 60, 90]:
        t0 = time.time()
        labels[T] = derive_labels(T)
        print(f"[derive] T={T}天: {len(labels[T])} 行  tamping={labels[T]['maintenance_type'].str.contains('tamping', na=False).sum()}  [{time.time()-t0:.0f}s]", flush=True)

    if not self_check(labels[60]):
        sys.exit(1)

    if labels_only:
        for T in [30, 60, 90]:
            labels[T].to_csv(WS / f'data_processed/labels_strict{T}_region5.csv', index=False)
        print("已保存 labels_strict30/60/90_region5.csv（仅标签，未跑 LOPO）", flush=True)
        sys.exit(0)

    feat_df = pd.read_parquet(WS / 'data_processed/features_region5_cochlear_v3.parquet')
    cols = cochlear_cols(feat_df)
    results = {}
    out_path = RES / 'label_window_robustness.json'
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding='utf-8'))

    for T in [30, 60, 90]:
        key = f'strict{T}'
        if key in results:
            print(f"[跳过] {key} 已有", flush=True)
            continue
        all_idx, y = build_labels(feat_df, labels[T])
        pass_arr = feat_df['pass_id'].values[all_idx]
        t0 = time.time()
        res = lopo_eval(feat_df, cols, all_idx, y, pass_arr)
        results[key] = {
            'time_window_days': T, 'pos': int(y.sum()), 'neg': int((y==0).sum()),
            'prevalence': round(float(y.mean()), 4),
            'PR_AUC': res['pr_mean'], 'PR_std': res['pr_std'],
            'ROC_AUC': res['roc_mean'], 'pr_folds': res['pr_folds'],
        }
        print(f"[{key}] T={T}天: pos={results[key]['pos']} 患病率={results[key]['prevalence']}  "
              f"PR={res['pr_mean']:.4f}±{res['pr_std']:.4f}  ROC={res['roc_mean']:.4f}  [{time.time()-t0:.0f}s]", flush=True)
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n保存: {out_path.name}", flush=True)
