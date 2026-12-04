"""
步骤 8a：时间泛化（temporal generalization）—— 2014 训练 → 2015 测试

背景（关键数据事实）：
  捣固正例只落在 2014（8 个事件 E017-E081，16110 窗口）和 2015（2 个事件 E104/E143，
  14339 窗口）两年；2016 无任何正例。因此原计划的"2013-15 训 → 2016+ 测"**不可行**，
  改成更有意义、也更能说服审稿人的版本：

    train = 2014 所有趟车（8 个捣固事件），test = 2015 所有趟车（2 个**全新**事件 E104/E143）。

  这检验的是"模型能否检测训练时**从未见过**的全新捣固事件"，比 LOPO（同趟车内的位置泛化）
  难得多，是部署场景的真实上界。E104/E143 在训练集里一个窗口都没有 → 零泄漏。

协议（复用冻结协议，除折叠方式外完全一致）：
  - 特征：耳蜗 846d（cochlear_cols）
  - 标签：strict60 + maintenance_type 含 'tamping'（labels_strict60_region5.csv）
  - 模型：XGBoost(n=300, depth=6, lr=0.1, scale_pos_weight=训练集平衡)
  - 预处理：StandardScaler 拟合于训练趟车，再 transform 测试趟车
  - 负样本：全负（不子采样）
  - 随机：seed=42

输出三组数字（互为参照）：
  A. 正向：train=2014 → test=2015（核心数字，事件级泛化）
  B. 反向：train=2015 → test=2014（小数据训、大数据测，稳健性对照）
  C. 引用：冻结 LOPO 25-fold = 0.9290（"无时间漂移"上界参照，不重算）

  若 A 显著低于 C，说明存在时间/事件漂移（值得写成"泛化边界"）；若 A ≈ C，说明特征对时间鲁棒。

输出：results/temporal_generalization.json
"""
import sys, os, time, warnings, json
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb

sys.path.insert(0, str(Path('d:/RAILWAY/workspace/region5/src')))
from noise_module import cochlear_cols

WS = Path('d:/RAILWAY/workspace/region5')
RES = WS / 'experiments/results'

# ── 复用冻结协议的标签构建（与 eval_noise_module.py 完全一致）─────────
def build_labels(feat_df, labels_df):
    df = feat_df.copy()
    df['_key'] = df['pass_id'] + '_' + df['center_pos'].round(1).astype(str)
    k2i = {k: i for i, k in enumerate(df['_key'].values)}
    tgt = labels_df[labels_df['maintenance_type'].str.contains('tamping', na=False)].copy()
    tgt['_key'] = tgt['pass_id'] + '_' + tgt['center_pos'].round(1).astype(str)
    pos_set = set(tgt['_key']) & set(k2i.keys())
    neg_set = set(df['_key']) - pos_set
    all_keys = sorted(pos_set | neg_set)
    pos_idx = np.array([k2i[k] for k in all_keys if k in pos_set], dtype=np.intp)
    neg_idx = np.array([k2i[k] for k in all_keys if k in neg_set], dtype=np.intp)
    rng = np.random.RandomState(42)
    max_neg = len(pos_idx) * 3
    if len(neg_idx) > max_neg:
        neg_idx = neg_idx[rng.choice(len(neg_idx), max_neg, replace=False)]
    all_idx = np.concatenate([pos_idx, neg_idx])
    y = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
    return all_idx, y

# ── 时间切分评估：train_year → test_year ─────────────────────────────
def temporal_eval(df, cols, all_idx, y, pass_arr, train_year, test_year):
    X = np.nan_to_num(df[cols].values.astype(np.float32)[all_idx], nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, -1e8, 1e8)
    year = np.array([int(p[:4]) for p in pass_arr], dtype=np.int32)
    tr = year == train_year
    te = year == test_year
    n_tr_pos, n_tr_neg = int(y[tr].sum()), int((y[tr] == 0).sum())
    n_te_pos, n_te_neg = int(y[te].sum()), int((y[te] == 0).sum())

    sc = StandardScaler()
    X_tr = sc.fit_transform(X[tr])
    X_te = sc.transform(X[te])
    pw = n_tr_neg / max(n_tr_pos, 1)
    m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                          scale_pos_weight=pw, random_state=42, verbosity=0, n_jobs=-1)
    m.fit(X_tr, y[tr])
    prob = m.predict_proba(X_te)[:, 1]
    pr = average_precision_score(y[te], prob)
    roc = roc_auc_score(y[te], prob) if len(np.unique(y[te])) > 1 else float('nan')

    # 测试窗口上的 bootstrap 95% CI（不重训，只重采样测试集预测）
    rng = np.random.RandomState(42)
    prs_boot = []
    n_te = len(y[te])
    for _ in range(2000):
        idx = rng.choice(n_te, n_te, replace=True)
        prs_boot.append(average_precision_score(y[te][idx], prob[idx]))
    lo, hi = np.percentile(prs_boot, [2.5, 97.5])

    return {
        'train_year': train_year, 'test_year': test_year,
        'n_train': int(tr.sum()), 'n_test': int(te.sum()),
        'train_pos': n_tr_pos, 'train_neg': n_tr_neg,
        'test_pos': n_te_pos, 'test_neg': n_te_neg,
        'PR_AUC': float(pr), 'ROC_AUC': float(roc),
        'PR_boot_ci95': [float(lo), float(hi)],
    }

if __name__ == '__main__':
    RES.mkdir(parents=True, exist_ok=True)
    feat_df = pd.read_parquet(WS / 'data_processed/features_region5_cochlear_v3.parquet')
    labels_df = pd.read_csv(WS / 'data_processed/labels_strict60_region5.csv')
    cols = cochlear_cols(feat_df)
    all_idx, y = build_labels(feat_df, labels_df)
    pass_arr = feat_df['pass_id'].values[all_idx]
    year = np.array([int(p[:4]) for p in pass_arr], dtype=np.int32)
    print(f"特征 {len(cols)}d | 正 {int(y.sum())} 负 {int((y==0).sum())} | 年份分布: "
          f"{dict(zip(*np.unique(year, return_counts=True)))}", flush=True)

    out = {}
    t0 = time.time()
    out['A_2014_to_2015'] = temporal_eval(feat_df, cols, all_idx, y, pass_arr, 2014, 2015)
    print(f"\n[A 正向] 2014→2015: PR={out['A_2014_to_2015']['PR_AUC']:.4f} "
          f"(95%CI {out['A_2014_to_2015']['PR_boot_ci95']}) ROC={out['A_2014_to_2015']['ROC_AUC']:.4f} "
          f"[{time.time()-t0:.0f}s]", flush=True)

    t0 = time.time()
    out['B_2015_to_2014'] = temporal_eval(feat_df, cols, all_idx, y, pass_arr, 2015, 2014)
    print(f"[B 反向] 2015→2014: PR={out['B_2015_to_2014']['PR_AUC']:.4f} "
          f"(95%CI {out['B_2015_to_2014']['PR_boot_ci95']}) ROC={out['B_2015_to_2014']['ROC_AUC']:.4f} "
          f"[{time.time()-t0:.0f}s]", flush=True)

    out['C_reference_LOPO_846d'] = {'PR_AUC': 0.9290, 'note': '冻结协议 LOPO 25-fold（无时间漂移上界，引自 complete_tf_cwt_comparison.json）'}

    with open(RES / 'temporal_generalization.json', 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n保存: {RES / 'temporal_generalization.json'}", flush=True)
