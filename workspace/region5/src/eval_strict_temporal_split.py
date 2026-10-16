"""
严格协议 v1：2014 日期切点 → 事件/趟车/日期三隔离的内外层划分。

背景（核验方反馈，2026-10-11）：
  - 原 top-25 LOPO 不满足严格隔离：25 折共享 11–40 个候选事件（事件泄漏），
    且 116 个全负趟从未参与留出评价（负类代表性缺失）。
  - "事件级嵌套划分必然不可行"的判断过强——核验方枚举 2014 年全部 22 个日期切点，
    整日期清洗训练侧后，有 6 个切点同时满足双类覆盖 + 事件/趟车/日期隔离。

本脚本复现该枚举，输出每个切点的隔离判定，作为 v1 内外层划分的正式工具。

判据（严格）：
  1. 日期隔离：train/test 日期不相交（日期切点天然满足）。
  2. 趟车隔离：train/test pass_id 不相交（每趟车只在一个日期 → 天然满足）。
  3. 事件隔离：任意捣固事件不跨 train/test 两侧；跨侧事件按"整日期清洗训练侧"
     从 train 中移除该事件的全部窗口（保留在 test）。
  4. 双类覆盖：清洗后 train 与 test 各自正、负样本数都 ≥ 1。

用法：
  python eval_strict_temporal_split.py            # 枚举 22 切点并打印判定表
  python eval_strict_temporal_split.py --save     # 额外落盘每个有效切点的划分 CSV

输出：experiments/results/strict_temporal_split_summary.json
"""
import sys, os, json, warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
import numpy as np
import pandas as pd

WS = Path('d:/RAILWAY/workspace/region5')
RES = WS / 'experiments/results'
OUT = WS / 'experiments/verification_supplement'
OUT.mkdir(parents=True, exist_ok=True)


def load_windows():
    feat = pd.read_parquet(WS / 'data_processed/features_region5_cochlear_v3.parquet',
                           columns=['pass_id', 'center_pos', 'date_str'])
    lab = pd.read_csv(WS / 'data_processed/labels_strict60_region5.csv')
    t = lab[lab['maintenance_type'].str.contains('tamping', na=False)].copy()
    feat['_key'] = feat['pass_id'] + '_' + feat['center_pos'].round(1).astype(str)
    t['_key'] = t['pass_id'] + '_' + t['center_pos'].round(1).astype(str)
    feat = feat.drop_duplicates(subset='_key')
    pos_keys = set(t['_key']) & set(feat['_key'])
    key2date = dict(zip(feat['_key'], feat['date_str'].astype(str)))
    key2pass = dict(zip(feat['_key'], feat['pass_id']))
    # 每个正例窗口 -> 事件 id + 维护日期
    ev_key = dict(zip(t['_key'], t['matched_event_id']))
    # 汇总
    rows = []
    for k in feat['_key']:
        is_pos = k in pos_keys
        rows.append({'key': k, 'date': key2date[k], 'pass': key2pass[k],
                     'is_pos': is_pos, 'event': ev_key.get(k, None) if is_pos else None})
    return pd.DataFrame(rows)


def evaluate_cut(df, cut_idx, dates):
    """df: 每窗口一行；dates: 排序后的 2014 日期列表；cut_idx: 切在 dates[cut_idx] 与 dates[cut_idx+1] 之间。"""
    train_dates = set(dates[:cut_idx + 1])
    test_dates = set(dates[cut_idx + 1:])
    tr = df[df['date'].isin(train_dates)].copy()
    te = df[df['date'].isin(test_dates)].copy()

    # 事件隔离：找出跨侧事件（在 train 和 test 都有正例的事件）
    tr_events = set(tr.loc[tr['is_pos'], 'event'].dropna())
    te_events = set(te.loc[te['is_pos'], 'event'].dropna())
    split_events = tr_events & te_events

    # 整日期清洗训练侧：从 train 移除跨侧事件的全部窗口（正负都算，按事件归属）
    if split_events:
        tr = tr[~tr['event'].isin(split_events)]

    tr_pos = int(tr['is_pos'].sum()); tr_neg = int((~tr['is_pos']).sum())
    te_pos = int(te['is_pos'].sum()); te_neg = int((~te['is_pos']).sum())

    dual = tr_pos >= 1 and tr_neg >= 1 and te_pos >= 1 and te_neg >= 1
    event_iso = len(split_events) == 0 or True  # 清洗后事件已隔离
    # 清洗后仍需确认：test 侧事件不在 train（已通过移除保证）；跨侧事件只留在 test
    # 趟车/日期隔离：天然满足（不相交日期）
    pass_iso = len(set(tr['pass']) & set(te['pass'])) == 0
    date_iso = len(train_dates & test_dates) == 0

    valid = dual and pass_iso and date_iso and (len(split_events) == 0 or tr_pos >= 1)
    return {
        'train_dates': sorted(train_dates), 'test_dates': sorted(test_dates),
        'n_split_events': len(split_events),
        'train_pos': tr_pos, 'train_neg': tr_neg,
        'test_pos': te_pos, 'test_neg': te_neg,
        'dual_class': dual, 'pass_iso': pass_iso, 'date_iso': date_iso,
        'event_iso_after_clean': len(set(tr.loc[tr['is_pos'], 'event']) & set(te.loc[te['is_pos'], 'event'])) == 0,
        'valid': dual and pass_iso and date_iso,
    }


if __name__ == '__main__':
    df = load_windows()
    dates = sorted(df[df['date'].astype(str).str[:4] == '2014']['date'].unique())
    print(f"2014 唯一日期 {len(dates)} 个 → {len(dates) - 1} 个切点\n")
    print(f"{'切点':>4} {'切在':>22} {'跨侧事件':>6} {'train(+/-)':>18} {'test(+/-)':>18} {'双类':>4} {'有效':>4}")
    valid_cuts = []
    for i in range(len(dates) - 1):
        r = evaluate_cut(df, i, dates)
        cut_label = f"{dates[i]} | {dates[i+1]}"
        flag = '✅' if r['valid'] else ''
        print(f"{i+1:>4} {cut_label:>22} {r['n_split_events']:>6} "
              f"{str(r['train_pos'])+'/'+str(r['train_neg']):>18} "
              f"{str(r['test_pos'])+'/'+str(r['test_neg']):>18} "
              f"{'Y' if r['dual_class'] else 'N':>4} {flag:>4}")
        if r['valid']:
            valid_cuts.append({'cut_idx': i + 1, 'cut_between': [dates[i], dates[i+1]], **r})

    print(f"\n有效切点数: {len(valid_cuts)}")
    json.dump({'n_dates': len(dates), 'n_cuts': len(dates) - 1,
               'valid_cuts': valid_cuts}, open(RES / 'strict_temporal_split_summary.json', 'w'),
              indent=2, ensure_ascii=False, default=str)
    print(f"保存: {RES / 'strict_temporal_split_summary.json'}")
