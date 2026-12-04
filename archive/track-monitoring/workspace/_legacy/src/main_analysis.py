#!/usr/bin/env python
"""
Railway Track Fault Analysis — 5-Dimension Comprehensive Report
================================================================
输入:
  - maintenance_event_spatial_candidates_all.csv  (180 条维修事件)
  - three_type_location_campaigns.csv            (52 个 campaign)
  - outputs/location_mileage_mapping.csv         (GPS→里程映射结果)
  - ground_truth_rail_layout_GPS/               (轨道几何, 用于计算区域长度)

五大维度:
  1. 故障类型分类统计
  2. 区域分布分析 (region + 里程热点)
  3. 维修时间分析
  4. 发生频率分析
  5. 活动情况分析

三项产出:
  A. 故障总览表 (region × 故障类型交叉统计)
  B. 热点区段清单 (TOP N 问题里程段)
  C. 事件-窗口映射表 (可直接用于振动数据切片)
"""

import sys
import os
import logging
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

# ── Paths ──────────────────────────────────────────────────────────
ROOT = Path(r"d:\RAILWAY")
DATA = ROOT / "railwaydata"
OUT  = ROOT / "workspace" / "outputs"
FIG  = OUT / "figures"
TAB  = OUT / "tables"
LOG  = ROOT / "workspace" / "logs"

# Input paths
EVENTS_CSV      = DATA / "maintenance_event_spatial_candidates_all.csv"
CAMPAIGNS_CSV   = DATA / "three_type_location_campaigns.csv"
LOCATIONS_CSV   = DATA / "location_spatial_mapping_candidates.csv"
MILEAGE_CSV     = OUT / "location_mileage_mapping.csv"
GT_DIR          = DATA / "data_files" / "ground_truth_rail_layout_GPS"

# ── Logging ─────────────────────────────────────────────────────────
LOG.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(LOG / f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
                            encoding='utf-8'),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ── Plot style ─────────────────────────────────────────────────────
# Set Chinese font for matplotlib (use Microsoft YaHei on Windows)
_font_candidates = ['Microsoft YaHei', 'SimHei', 'WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'sans-serif']
_available = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
_selected = None
for _f in _font_candidates:
    if _f in _available:
        _selected = _f
        break
if _selected:
    plt.rcParams['font.sans-serif'] = [_selected, 'DejaVu Sans', 'Arial']
else:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False  # Fix minus sign display

plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
    'figure.facecolor': 'white',
})
COLORS = ['#2196F3', '#FF5722', '#4CAF50', '#FFC107', '#9C27B0',
          '#00BCD4', '#795548', '#E91E63']


# ╔══════════════════════════════════════════════════════════════════╗
# ║  LOAD DATA                                                      ║
# ╚══════════════════════════════════════════════════════════════════╝

def load_data():
    """Load all input CSVs and return merged analysis-ready DataFrames."""
    log.info("=" * 60)
    log.info("加载数据...")

    events = pd.read_csv(EVENTS_CSV)
    log.info(f"  维修事件: {len(events)} 条, {events['event_id'].nunique()} 个唯一事件")

    campaigns = pd.read_csv(CAMPAIGNS_CSV)
    log.info(f"  Campaigns: {len(campaigns)} 个")

    locations = pd.read_csv(LOCATIONS_CSV)
    log.info(f"  位置映射: {len(locations)} 个")

    # Load GPS→mileage mapping (computed in step 1)
    if MILEAGE_CSV.exists():
        mileage = pd.read_csv(MILEAGE_CSV)
        log.info(f"  里程映射: {len(mileage)} 个位置")
    else:
        log.warning("里程映射文件不存在, 请先运行 gps_mileage_mapper.py")
        mileage = None

    # Load ground truth to compute region lengths
    region_lengths = {}
    for fname in sorted(os.listdir(GT_DIR)):
        if not fname.endswith('.csv'):
            continue
        parts = fname.replace('.csv', '').split('_')
        region = int(parts[0].replace('region', ''))
        direction = parts[1]
        df = pd.read_csv(GT_DIR / fname, header=None)
        length = df[0].max() - df[0].min()
        key = (region, direction)
        if key not in region_lengths:
            region_lengths[key] = 0.0
        region_lengths[key] = max(region_lengths[key], length)
    log.info(f"  轨道区域长度: {len(region_lengths)} 条 (region×direction)")

    # Total track-km per direction
    total_km = {}
    for (r, d), length_m in region_lengths.items():
        total_km[d] = total_km.get(d, 0) + length_m
    log.info(f"  总里程 inbound: {total_km.get('inbound', 0)/1000:.1f} km, "
             f"outbound: {total_km.get('outbound', 0)/1000:.1f} km")

    return events, campaigns, locations, mileage, region_lengths


# ╔══════════════════════════════════════════════════════════════════╗
# ║  DIMENSION 1: 故障类型分类统计                                    ║
# ╚══════════════════════════════════════════════════════════════════╝

def analyze_fault_types(events, campaigns):
    """
    一级分类: work_family (维修工作族)
    二级分类: monitoring_grade (G1~G5 严重程度)
    统计: 次数, 占比, 平均里程窗口宽度
    """
    log.info("=" * 60)
    log.info("维度1: 故障类型分类统计")

    # ── 1a. 一级分类: work_family ──
    wf_counts = events['work_family'].value_counts()
    wf_pct = (100 * wf_counts / wf_counts.sum()).round(1)

    log.info(f"  一级分类 ({len(wf_counts)} 类):")
    for k, v in wf_counts.items():
        log.info(f"    {k:40s}: {v:3d} 次 ({wf_pct[k]:5.1f}%)")

    # ── 1b. 二级分类: monitoring_grade ──
    mg_order = ['G1_high_direct_track_component',
                'G2_medium_high_geometry_support',
                'G3_medium_indirect_support',
                'G4_low_unclear',
                'G5_low_not_track_fault']
    mg_counts = events['monitoring_grade'].value_counts()
    log.info(f"  二级分类 ({len(mg_counts)} 级):")
    for g in mg_order:
        if g in mg_counts.index:
            log.info(f"    {g}: {mg_counts[g]} 次")

    # ── 1c. 交叉统计: work_family × monitoring_grade ──
    cross = pd.crosstab(events['work_family'], events['monitoring_grade'])
    log.info(f"  交叉统计表: {cross.shape[0]} 类型 × {cross.shape[1]} 等级")

    # ── 1d. 平均里程窗口宽度 ──
    if 'mileage_window_start_m' in campaigns.columns:
        campaigns['window_width_m'] = (
            campaigns['mileage_window_end_m'] - campaigns['mileage_window_start_m']
        )
        # Per target_type
        width_stats = campaigns.groupby('target_type')['window_width_m'].agg(
            ['count', 'mean', 'median', 'min', 'max']
        ).round(0)
        log.info(f"  按类型的里程窗口宽度 (m):")
        for tt, row in width_stats.iterrows():
            log.info(f"    {tt}: 均值={row['mean']:.0f}m, 中位数={row['median']:.0f}m, "
                     f"范围=[{row['min']:.0f}, {row['max']:.0f}]")

    # ── Plot: 故障类型饼图 + 柱状图 ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # Pie: work_family
    colors1 = COLORS[:len(wf_counts)]
    wedges, texts, autotexts = axes[0].pie(
        wf_counts.values, labels=None, autopct='%1.1f%%',
        colors=colors1, startangle=90, pctdistance=0.6,
    )
    axes[0].set_title('故障类型分布 (work_family)', fontweight='bold')
    axes[0].legend(wedges, [f'{k}\n({v}次)' for k, v in wf_counts.items()],
                   loc='center left', bbox_to_anchor=(1, 0.5), fontsize=7)

    # Bar: work_family counts
    bars1 = axes[1].barh(list(wf_counts.index)[::-1], list(wf_counts.values)[::-1],
                         color=colors1[::-1])
    axes[1].set_xlabel('次数')
    axes[1].set_title('各类型故障次数', fontweight='bold')
    for bar, v in zip(bars1, list(wf_counts.values)[::-1]):
        axes[1].text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                     str(v), va='center', fontsize=9)

    # Bar: monitoring_grade counts
    valid_mg = [g for g in mg_order if g in mg_counts.index]
    mg_labels = [g.split('_')[0].upper() for g in valid_mg]
    mg_vals = [mg_counts[g] for g in valid_mg]
    colors2 = ['#d32f2f', '#f57c00', '#fbc02d', '#7cb342', '#90a4ae'][:len(mg_vals)]
    bars2 = axes[2].bar(mg_labels, mg_vals, color=colors2, edgecolor='white')
    axes[2].set_ylabel('次数')
    axes[2].set_title('监测等级分布 (monitoring_grade)', fontweight='bold')
    for bar, v in zip(bars2, mg_vals):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     str(v), ha='center', fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG / 'dim1_fault_type_distribution.png')
    plt.close(fig)
    log.info(f"  图表已保存: dim1_fault_type_distribution.png")

    return {
        'work_family_counts': wf_counts,
        'monitoring_grade_counts': mg_counts,
        'cross_table': cross,
        'width_stats': width_stats if 'window_width_m' in campaigns.columns else None,
    }


# ╔══════════════════════════════════════════════════════════════════╗
# ║  DIMENSION 2: 区域分布分析                                        ║
# ╚══════════════════════════════════════════════════════════════════╝

def analyze_regional_distribution(events, campaigns, mileage, region_lengths):
    """
    按 region 聚合, 识别热点区段, inbound/outbound 对比.
    仅使用 spatial_confidence ∈ {high, medium_review} 的记录.
    """
    log.info("=" * 60)
    log.info("维度2: 区域分布分析")

    # ── Filter to spatially-reliable events ──
    VALID_QUALITY = ['corridor_same_region_candidate', 'single_point_region_candidate']
    events_valid = events[events['spatial_mapping_quality'].isin(VALID_QUALITY)].copy()
    log.info(f"  空间可靠事件: {len(events_valid)}/{len(events)}")

    # ── 2a. 每个 region 的故障总次数 ──
    # Use candidate_region_from_geocode; parse multi-region like '8.0;6.0'
    region_counter = Counter()
    for _, row in events_valid.iterrows():
        rs = str(row.get('candidate_region_from_geocode', ''))
        if pd.isna(row.get('candidate_region_from_geocode')):
            continue
        for part in rs.split(';'):
            try:
                region_counter[int(float(part.strip()))] += 1
            except ValueError:
                pass

    log.info(f"  各 region 故障次数:")
    for r in sorted(region_counter.keys()):
        log.info(f"    Region {r}: {region_counter[r]} 次")

    # ── 2b. 区域密度 (次数/km) ──
    # Use inbound track length as region length
    region_density = {}
    for region in sorted(region_counter.keys()):
        inbound_len = region_lengths.get((region, 'inbound'), 0)
        outbound_len = region_lengths.get((region, 'outbound'), 0)
        avg_len_m = (inbound_len + outbound_len) / 2 if inbound_len and outbound_len else max(inbound_len, outbound_len)
        if avg_len_m > 0:
            density = region_counter[region] / (avg_len_m / 1000)  # per km
            region_density[region] = density

    log.info(f"  区域故障密度 (次/km):")
    for r in sorted(region_density.keys()):
        log.info(f"    Region {r}: {region_density[r]:.1f} 次/km")

    # ── 2c. 每个 region 内故障类型分布 ──
    # Parse region per event, explode multi-region
    records = []
    for _, row in events_valid.iterrows():
        rs = str(row.get('candidate_region_from_geocode', ''))
        if pd.isna(row.get('candidate_region_from_geocode')):
            continue
        wf = row.get('work_family', 'unknown')
        for part in rs.split(';'):
            try:
                r = int(float(part.strip()))
                records.append({'region': r, 'work_family': wf})
            except ValueError:
                pass

    region_type_df = pd.DataFrame(records)
    if len(region_type_df) > 0:
        region_cross = pd.crosstab(region_type_df['region'], region_type_df['work_family'])
        log.info(f"  Region × 故障类型交叉表: {region_cross.shape}")

    # ── 2d. 热点区段识别 ──
    # Use campaigns with mileage windows
    valid_campaigns = campaigns[
        campaigns['spatial_confidence'].isin(['high', 'medium_review'])
    ].copy()

    if 'mileage_window_start_m' in valid_campaigns.columns:
        # Create overlapping 200m bins and count events
        hotspots = []
        for _, row in valid_campaigns.iterrows():
            if pd.isna(row['mileage_window_start_m']):
                continue
            rs = str(row.get('candidate_region_from_geocode', ''))
            for part in rs.split(';'):
                try:
                    region = int(float(part.strip()))
                except ValueError:
                    continue
                start = row['mileage_window_start_m']
                end = row['mileage_window_end_m']
                if pd.notna(start) and pd.notna(end):
                    mid = (start + end) / 2
                    hotspots.append({
                        'region': region,
                        'location_clean': row['location_clean'],
                        'target_type': row['target_type'],
                        'mileage_center_m': mid,
                        'mileage_start_m': start,
                        'mileage_end_m': end,
                        'date_start': row['date_start'],
                        'date_end': row['date_end'],
                        'n_events': row.get('n_events', 1),
                        'spatial_confidence': row['spatial_confidence'],
                    })
        hotspots_df = pd.DataFrame(hotspots)
        if len(hotspots_df) > 0:
            hotspots_df = hotspots_df.sort_values('n_events', ascending=False)
            log.info(f"  热点区段: {len(hotspots_df)} 个 campaign 位置")
            log.info(f"  TOP 5 高频区段:")
            for i, (_, h) in enumerate(hotspots_df.head(5).iterrows()):
                log.info(f"    #{i+1}: Region {h['region']}, "
                         f"里程 {h['mileage_start_m']:.0f}-{h['mileage_end_m']:.0f}m, "
                         f"{h['target_type']}, {h['n_events']}次, "
                         f"位置: {h['location_clean'][:40]}")
        else:
            hotspots_df = pd.DataFrame()
    else:
        hotspots_df = pd.DataFrame()

    # ── 2e. 方向对比 ──
    dir_counts = events_valid['direction_norm'].value_counts()
    log.info(f"  方向分布: {dict(dir_counts)}")

    # ── Plot: Region distribution ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar: events per region
    regions_sorted = sorted(region_counter.keys())
    counts_sorted = [region_counter[r] for r in regions_sorted]
    ax = axes[0]
    bars = ax.bar([str(r) for r in regions_sorted], counts_sorted,
                  color=COLORS[:len(regions_sorted)], edgecolor='white')
    ax.set_xlabel('Region')
    ax.set_ylabel('故障次数')
    ax.set_title('各 Region 故障次数', fontweight='bold')
    for bar, v in zip(bars, counts_sorted):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                str(v), ha='center', fontsize=9)

    # Bar: density (次/km)
    ax = axes[1]
    dens_regions = sorted(region_density.keys())
    dens_vals = [region_density[r] for r in dens_regions]
    bars = ax.bar([str(r) for r in dens_regions], dens_vals,
                  color=COLORS[:len(dens_regions)], edgecolor='white')
    ax.set_xlabel('Region')
    ax.set_ylabel('故障密度 (次/km)')
    ax.set_title('各 Region 故障密度', fontweight='bold')
    for bar, v in zip(bars, dens_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{v:.1f}', ha='center', fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG / 'dim2_region_distribution.png')
    plt.close(fig)
    log.info(f"  图表已保存: dim2_region_distribution.png")

    return {
        'region_counts': dict(region_counter),
        'region_density': region_density,
        'region_cross_table': region_cross if len(region_type_df) > 0 else None,
        'hotspots_df': hotspots_df,
        'direction_counts': dict(dir_counts),
    }


# ╔══════════════════════════════════════════════════════════════════╗
# ║  DIMENSION 3: 维修时间分析                                        ║
# ╚══════════════════════════════════════════════════════════════════╝

def analyze_temporal_patterns(events):
    """
    时间分布: 年/季/月频次, 季节性规律, 劣化周期.
    数据跨度: 2014-03 ~ 2016-04 (约2年)
    """
    log.info("=" * 60)
    log.info("维度3: 维修时间分析")

    events = events.copy()
    events['start_date_dt'] = pd.to_datetime(events['start_date_dt'], errors='coerce')
    events = events.dropna(subset=['start_date_dt'])
    events['year'] = events['start_date_dt'].dt.year
    events['month'] = events['start_date_dt'].dt.month
    events['quarter'] = events['start_date_dt'].dt.quarter
    events['year_month'] = events['start_date_dt'].dt.to_period('M')

    log.info(f"  可解析日期的事件: {len(events)}")
    log.info(f"  日期范围: {events['start_date_dt'].min().date()} ~ {events['start_date_dt'].max().date()}")

    # ── 3a. 年度统计 ──
    yearly = events.groupby('year').size()
    log.info(f"  年度统计:")
    for y, c in yearly.items():
        log.info(f"    {y}: {c} 次")

    # ── 3b. 月度统计 ──
    monthly = events.groupby('year_month').size()
    # Also by calendar month (all years combined) for seasonality
    seasonal = events.groupby('month').size()

    log.info(f"  月度频次:")
    for m in range(1, 13):
        c = seasonal.get(m, 0)
        bar = '█' * c
        log.info(f"    {m:2d}月: {c:2d} 次 {bar}")

    # ── 3c. 季度统计 ──
    quarterly = events.groupby(['year', 'quarter']).size()
    log.info(f"  季度统计:")
    for (y, q), c in quarterly.items():
        log.info(f"    {int(y)} Q{int(q)}: {c} 次")

    # ── 3d. 时间间隔分析 (同 location 相邻维护) ──
    events_sorted = events.sort_values(['location_clean', 'start_date_dt'])
    intervals = []
    for loc, grp in events_sorted.groupby('location_clean'):
        dates = grp['start_date_dt'].sort_values().tolist()
        for i in range(1, len(dates)):
            delta = (dates[i] - dates[i-1]).days
            intervals.append({
                'location_clean': loc,
                'date_prev': dates[i-1],
                'date_next': dates[i],
                'interval_days': delta,
            })
    intervals_df = pd.DataFrame(intervals)
    if len(intervals_df) > 0:
        log.info(f"  维护间隔统计 ({len(intervals_df)} 个间隔):")
        log.info(f"    均值: {intervals_df['interval_days'].mean():.0f} 天")
        log.info(f"    中位数: {intervals_df['interval_days'].median():.0f} 天")
        log.info(f"    最小值: {intervals_df['interval_days'].min()} 天")
        log.info(f"    最大值: {intervals_df['interval_days'].max()} 天")

    # ── Plot: Time series ──
    fig, axes = plt.subplots(2, 2, figsize=(16, 8))

    # Monthly trend line
    ax = axes[0, 0]
    monthly_idx = range(len(monthly))
    ax.plot(monthly_idx, monthly.values, 'o-', color=COLORS[0], linewidth=1.5, markersize=5)
    ax.set_xticks(monthly_idx[::3])
    ax.set_xticklabels([str(m) for m in monthly.index[::3]], rotation=45, fontsize=8)
    ax.set_ylabel('故障次数')
    ax.set_title('月度故障频次趋势', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.set_xlim(-0.5, len(monthly_idx) - 0.5)

    # Seasonal heatmap (year × month)
    ax = axes[0, 1]
    years = sorted(events['year'].unique())
    seasonal_matrix = np.zeros((len(years), 12))
    for y_idx, year in enumerate(years):
        for m in range(1, 13):
            seasonal_matrix[y_idx, m-1] = len(events[(events['year'] == year) & (events['month'] == m)])
    im = ax.imshow(seasonal_matrix, aspect='auto', cmap='YlOrRd')
    ax.set_xticks(range(12))
    ax.set_xticklabels([f'{m}月' for m in range(1, 13)], fontsize=7)
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels([str(int(y)) for y in years])
    ax.set_title('季节性热力图 (年×月)', fontweight='bold')
    plt.colorbar(im, ax=ax, label='次数')

    # Quarterly bar
    ax = axes[1, 0]
    quarterly_agg = quarterly.reset_index(name='count')
    quarterly_agg['label'] = quarterly_agg.apply(
        lambda r: f"{int(r['year'])}-Q{int(r['quarter'])}", axis=1
    )
    ax.bar(range(len(quarterly_agg)), quarterly_agg['count'],
           color=COLORS[2], edgecolor='white')
    ax.set_xticks(range(0, len(quarterly_agg), 2))
    ax.set_xticklabels(quarterly_agg['label'].iloc[::2], rotation=45, fontsize=8)
    ax.set_ylabel('故障次数')
    ax.set_title('季度故障频次', fontweight='bold')

    # Intervals histogram
    ax = axes[1, 1]
    if len(intervals_df) > 0:
        ax.hist(intervals_df['interval_days'], bins=20, color=COLORS[3], edgecolor='white')
        ax.axvline(intervals_df['interval_days'].median(), color='red', linestyle='--',
                   label=f"中位数={intervals_df['interval_days'].median():.0f}天")
        ax.set_xlabel('间隔天数')
        ax.set_ylabel('频次')
        ax.set_title('同位置维护间隔分布', fontweight='bold')
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, '无重复维护数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('同位置维护间隔分布 (无数据)', fontweight='bold')

    fig.tight_layout()
    fig.savefig(FIG / 'dim3_temporal_analysis.png')
    plt.close(fig)
    log.info(f"  图表已保存: dim3_temporal_analysis.png")

    return {
        'yearly': yearly,
        'monthly': monthly,
        'quarterly': quarterly,
        'seasonal': seasonal,
        'intervals_df': intervals_df,
    }


# ╔══════════════════════════════════════════════════════════════════╗
# ║  DIMENSION 4: 发生频率分析                                        ║
# ╚══════════════════════════════════════════════════════════════════╝

def analyze_frequency(events, campaigns, region_lengths):
    """
    整体频率, 区域频率, 类型频率, 复发率.
    """
    log.info("=" * 60)
    log.info("维度4: 发生频率分析")

    events = events.copy()
    events['start_date_dt'] = pd.to_datetime(events['start_date_dt'], errors='coerce')
    events = events.dropna(subset=['start_date_dt'])

    date_min = events['start_date_dt'].min()
    date_max = events['start_date_dt'].max()
    total_days = (date_max - date_min).days
    total_years = total_days / 365.25

    log.info(f"  数据跨度: {date_min.date()} ~ {date_max.date()} ({total_days}天 ≈ {total_years:.1f}年)")

    # ── 4a. 整体频率 ──
    n_events = len(events)
    annual_rate = n_events / total_years if total_years > 0 else 0
    monthly_rate = annual_rate / 12

    log.info(f"  整体频率:")
    log.info(f"    总事件数: {n_events}")
    log.info(f"    年均: {annual_rate:.1f} 次/年")
    log.info(f"    月均: {monthly_rate:.1f} 次/月")

    # ── 4b. 区域频率 (次/km/年) ──
    # Count events per region
    region_event_count = Counter()
    for _, row in events.iterrows():
        rs = str(row.get('candidate_region_from_geocode', ''))
        if pd.isna(row.get('candidate_region_from_geocode')):
            continue
        for part in rs.split(';'):
            try:
                region_event_count[int(float(part.strip()))] += 1
            except ValueError:
                pass

    region_freq = {}
    for region in sorted(region_event_count.keys()):
        # Use inbound length as reference (they're approximately equal)
        track_len_km = region_lengths.get((region, 'inbound'), 0) / 1000
        if track_len_km > 0:
            freq_per_km_yr = region_event_count[region] / track_len_km / total_years
            region_freq[region] = {
                'events': region_event_count[region],
                'track_km': round(track_len_km, 2),
                'events_per_km_per_year': round(freq_per_km_yr, 2),
            }

    log.info(f"  区域频率 (次/km/年):")
    for r in sorted(region_freq.keys()):
        d = region_freq[r]
        log.info(f"    Region {r}: {d['events_per_km_per_year']:.1f} 次/km/年 "
                 f"({d['events']}次 / {d['track_km']}km)")

    # ── 4c. 类型频率 ──
    wf_yearly = {}
    for wf, grp in events.groupby('work_family'):
        wf_yearly[wf] = len(grp) / total_years if total_years > 0 else 0

    log.info(f"  各类型年均频率:")
    for wf, freq in sorted(wf_yearly.items(), key=lambda x: -x[1]):
        log.info(f"    {wf}: {freq:.2f} 次/年")

    # ── 4d. 复发率 ──
    # Fraction of locations that had >1 maintenance of the SAME type
    events_sorted = events.sort_values(['location_clean', 'work_family', 'start_date_dt'])
    recurrence = defaultdict(list)
    for _, row in events_sorted.iterrows():
        key = (row['location_clean'], row['work_family'])
        recurrence[key].append(row['start_date_dt'])

    recurring = {k: v for k, v in recurrence.items() if len(v) > 1}
    total_locations = len(events['location_clean'].unique())
    recurrence_rate = len(recurring) / total_locations if total_locations > 0 else 0

    log.info(f"  复发率:")
    log.info(f"    不同位置数: {total_locations}")
    log.info(f"    复发 (同位置同类型≥2次) 的位置数: {len(recurring)}")
    log.info(f"    复发率: {recurrence_rate:.1%}")
    if recurring:
        top_recur = sorted(recurring.items(), key=lambda x: -len(x[1]))[:5]
        log.info(f"    TOP 5 复发位置:")
        for (loc, wf), dts in top_recur:
            log.info(f"      {loc[:40]} ({wf}): {len(dts)} 次")

    # ── Plot ──
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Annual rate by type
    ax = axes[0]
    wf_sorted = sorted(wf_yearly.items(), key=lambda x: -x[1])
    labels = [w[:30] for w, _ in wf_sorted]
    values = [v for _, v in wf_sorted]
    ax.barh(range(len(labels)), values, color=COLORS[:len(labels)])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel('次/年')
    ax.set_title('各类型年均故障频率', fontweight='bold')
    for i, v in enumerate(values):
        ax.text(v + 0.05, i, f'{v:.1f}', va='center', fontsize=8)

    # Regional frequency (次/km/年)
    ax = axes[1]
    r_sorted = sorted(region_freq.items())
    r_labels = [f'R{r}' for r, _ in r_sorted]
    r_vals = [d['events_per_km_per_year'] for _, d in r_sorted]
    bars = ax.bar(r_labels, r_vals, color=COLORS[:len(r_labels)], edgecolor='white')
    ax.set_xlabel('Region')
    ax.set_ylabel('次/km/年')
    ax.set_title('各区域故障频率密度', fontweight='bold')
    for bar, v in zip(bars, r_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{v:.1f}', ha='center', fontsize=9)

    # Recurrence pie
    ax = axes[2]
    ax.pie([len(recurring), total_locations - len(recurring)],
           labels=[f'复发\n({len(recurring)}个)', f'单次\n({total_locations - len(recurring)}个)'],
           colors=['#d32f2f', '#e0e0e0'], autopct='%1.1f%%', startangle=90)
    ax.set_title(f'复发率 = {recurrence_rate:.1%}', fontweight='bold')

    fig.tight_layout()
    fig.savefig(FIG / 'dim4_frequency_analysis.png')
    plt.close(fig)
    log.info(f"  图表已保存: dim4_frequency_analysis.png")

    return {
        'annual_rate': annual_rate,
        'monthly_rate': monthly_rate,
        'region_freq': region_freq,
        'work_family_yearly': wf_yearly,
        'recurrence_rate': recurrence_rate,
        'recurring_locations': recurring,
    }


# ╔══════════════════════════════════════════════════════════════════╗
# ║  DIMENSION 5: 活动情况分析                                        ║
# ╚══════════════════════════════════════════════════════════════════╝

def analyze_activity(campaigns, events, mileage):
    """
    作业规模, 活动聚集性, 维护前后振动对比窗口.
    """
    log.info("=" * 60)
    log.info("维度5: 活动情况分析")

    # ── 5a. 作业规模分布 ──
    if 'mileage_window_start_m' in campaigns.columns:
        campaigns = campaigns.copy()
        campaigns['window_width_m'] = (
            campaigns['mileage_window_end_m'] - campaigns['mileage_window_start_m']
        )
        valid = campaigns[campaigns['window_width_m'].notna() & (campaigns['window_width_m'] > 0)]

        log.info(f"  作业里程窗口统计 ({len(valid)} 个有窗口的 campaign):")
        log.info(f"    均值: {valid['window_width_m'].mean():.0f} m")
        log.info(f"    中位数: {valid['window_width_m'].median():.0f} m")
        log.info(f"    P25: {valid['window_width_m'].quantile(0.25):.0f} m")
        log.info(f"    P75: {valid['window_width_m'].quantile(0.75):.0f} m")

        # Classify: 局部 (< 500m), 中等 (500-2000m), 大修 (> 2000m)
        local = (valid['window_width_m'] < 500).sum()
        medium = ((valid['window_width_m'] >= 500) & (valid['window_width_m'] < 2000)).sum()
        major = (valid['window_width_m'] >= 2000).sum()
        log.info(f"    局部小修 (<500m): {local} 次")
        log.info(f"    中等区段 (500-2000m): {medium} 次")
        log.info(f"    区段大修 (>2000m): {major} 次")

        # By type
        width_by_type = valid.groupby('target_type')['window_width_m'].describe()
        log.info(f"  按类型的窗口宽度 (m):")
        for tt, row in width_by_type.iterrows():
            log.info(f"    {tt}: 均值={row['mean']:.0f}, 中位数={row['50%']:.0f}")

    else:
        valid = pd.DataFrame()
        local = medium = major = 0

    # ── 5b. 活动聚集性 ──
    # Group campaigns by date (month) and region, find clusters
    campaigns_dt = campaigns.copy()
    campaigns_dt['date_start_dt'] = pd.to_datetime(campaigns_dt['date_start'], errors='coerce')
    campaigns_dt = campaigns_dt.dropna(subset=['date_start_dt'])
    campaigns_dt['year_month'] = campaigns_dt['date_start_dt'].dt.to_period('M')

    # Count campaigns per month per region
    cluster_data = []
    for (ym, rs_str), grp in campaigns_dt.groupby(['year_month', 'candidate_region_from_geocode']):
        for part in str(rs_str).split(';'):
            try:
                r = int(float(part.strip()))
                cluster_data.append({
                    'year_month': str(ym),
                    'region': r,
                    'n_campaigns': len(grp),
                    'types': ','.join(grp['target_type'].unique()),
                })
            except ValueError:
                pass
    cluster_df = pd.DataFrame(cluster_data)
    if len(cluster_df) > 0:
        # Months with ≥3 campaigns in same region → cluster
        clusters = cluster_df[cluster_df['n_campaigns'] >= 3].sort_values(
            'n_campaigns', ascending=False
        )
        log.info(f"  活动聚集月份 (同region≥3个campaign): {len(clusters)} 个")
        for _, c in clusters.iterrows():
            log.info(f"    {c['year_month']} Region {c['region']}: {c['n_campaigns']} 个 campaign")

    # ── 5c. 维护前后振动对比窗口 ──
    # This is the KEY output: maps each campaign to vibration data windows
    vib_windows = []
    for _, row in campaigns.iterrows():
        target_type = row.get('target_type', '')
        location = row.get('location_clean', '')
        region_str = str(row.get('candidate_region_from_geocode', ''))
        spatial_conf = row.get('spatial_confidence', '')

        # Dates
        date_start = row.get('date_start', '')
        date_end = row.get('date_end', '')

        # Mileage window
        ms = row.get('mileage_window_start_m')
        me = row.get('mileage_window_end_m')

        # Vibration pass counts
        pre_lrv4306 = row.get('campaign_pre30_LRV4306_passes', 0) or 0
        work_lrv4306 = row.get('campaign_work_LRV4306_passes', 0) or 0
        post_lrv4306 = row.get('campaign_post30_LRV4306_passes', 0) or 0
        pre_lrv4313 = row.get('campaign_pre30_LRV4313_passes', 0) or 0
        post_lrv4313 = row.get('campaign_post30_LRV4313_passes', 0) or 0

        # Data availability flags
        has_pre4306 = pre_lrv4306 > 0
        has_post4306 = post_lrv4306 > 0
        has_work4306 = work_lrv4306 > 0
        has_both4306 = has_pre4306 and has_post4306

        has_pre4313 = pre_lrv4313 > 0
        has_post4313 = post_lrv4313 > 0

        # Determine vibration analysis readiness
        if spatial_conf in ('high', 'medium_review') and pd.notna(ms) and has_both4306:
            readiness = 'ready'  # 可直接用于振动分析
        elif spatial_conf in ('high', 'medium_review') and pd.notna(ms) and (has_pre4306 or has_post4306):
            readiness = 'partial'  # 仅有单侧数据
        elif spatial_conf == 'low_exclude':
            readiness = 'excluded_low_spatial'
        elif pd.isna(ms):
            readiness = 'excluded_no_mileage'
        else:
            readiness = 'no_vibration_data'

        vib_windows.append({
            'location_clean': location,
            'target_type': target_type,
            'candidate_region': region_str,
            'spatial_confidence': spatial_conf,
            'date_start': date_start,
            'date_end': date_end,
            'mileage_start_m': ms,
            'mileage_end_m': me,
            'window_width_m': (me - ms) if pd.notna(ms) and pd.notna(me) else None,
            'directions': row.get('directions', ''),
            'n_events': row.get('n_events', 0),
            'pre30_LRV4306_passes': int(pre_lrv4306),
            'work_LRV4306_passes': int(work_lrv4306),
            'post30_LRV4306_passes': int(post_lrv4306),
            'pre30_LRV4313_passes': int(pre_lrv4313),
            'post30_LRV4313_passes': int(post_lrv4313),
            'vibration_data_available': has_both4306,
            'pre_only': has_pre4306 and not has_post4306,
            'post_only': has_post4306 and not has_pre4306,
            'readiness': readiness,
            'type_of_work': str(row.get('type_of_work_examples', '') or '')[:100],
        })

    vib_df = pd.DataFrame(vib_windows)
    readiness_counts = vib_df['readiness'].value_counts()
    log.info(f"  振动分析就绪度:")
    for status, count in readiness_counts.items():
        log.info(f"    {status}: {count} 个 campaign")
    log.info(f"  其中 ready (可直接用于振动分析): {readiness_counts.get('ready', 0)} 个")

    # ── Plot ──
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Window width histogram
    ax = axes[0]
    if len(valid) > 0:
        ax.hist(valid['window_width_m'], bins=25, color=COLORS[0], edgecolor='white')
        ax.axvline(valid['window_width_m'].median(), color='red', linestyle='--',
                   label=f"中位数={valid['window_width_m'].median():.0f}m")
        ax.set_xlabel('里程窗口宽度 (m)')
        ax.set_ylabel('频次')
        ax.set_title('维护活动规模分布', fontweight='bold')
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, '无数据', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('维护活动规模分布 (无数据)', fontweight='bold')

    # Scale pie
    ax = axes[1]
    ax.pie([local, medium, major],
           labels=[f'局部小修\n<500m ({local})',
                   f'中等区段\n500-2000m ({medium})',
                   f'区段大修\n>2000m ({major})'],
           colors=['#4CAF50', '#FFC107', '#F44336'],
           autopct='%1.1f%%', startangle=90)
    ax.set_title('作业规模分类', fontweight='bold')

    # Readiness pie
    ax = axes[2]
    rdy = readiness_counts.get('ready', 0)
    partial = readiness_counts.get('partial', 0)
    excluded = sum(v for k, v in readiness_counts.items() if k.startswith('excluded'))
    no_data = readiness_counts.get('no_vibration_data', 0)
    ax.pie([rdy, partial, excluded, no_data],
           labels=[f'就绪 ({rdy})', f'部分 ({partial})',
                   f'排除 ({excluded})', f'无数据 ({no_data})'],
           colors=['#4CAF50', '#FFC107', '#F44336', '#9E9E9E'],
           autopct='%1.1f%%', startangle=90)
    ax.set_title('振动分析就绪度', fontweight='bold')

    fig.tight_layout()
    fig.savefig(FIG / 'dim5_activity_analysis.png')
    plt.close(fig)
    log.info(f"  图表已保存: dim5_activity_analysis.png")

    return {
        'vib_windows_df': vib_df,
        'readiness_counts': readiness_counts,
        'local_repairs': local,
        'medium_repairs': medium,
        'major_repairs': major,
        'cluster_df': cluster_df,
    }


# ╔══════════════════════════════════════════════════════════════════╗
# ║  OUTPUTS: 三项产出表                                             ║
# ╚══════════════════════════════════════════════════════════════════╝

def produce_outputs(events, campaigns, results):
    """
    A. 故障总览表: region × 故障类型交叉统计
    B. 热点区段清单: TOP 问题里程段
    C. 事件-窗口映射表: 可直接用于振动数据切片
    """
    log.info("=" * 60)
    log.info("产出: 三张核心表")

    # ── A. 故障总览表 ──
    events_dt = events.copy()
    events_dt['start_date_dt'] = pd.to_datetime(events_dt['start_date_dt'], errors='coerce')

    overview_rows = []
    for _, row in events_dt.iterrows():
        rs = str(row.get('candidate_region_from_geocode', ''))
        if pd.isna(row.get('candidate_region_from_geocode')):
            continue
        for part in rs.split(';'):
            try:
                r = int(float(part.strip()))
            except ValueError:
                continue
            overview_rows.append({
                'region': r,
                'work_family': row['work_family'],
                'monitoring_grade': row['monitoring_grade'],
                'event_id': row['event_id'],
                'date': row['start_date_dt'],
                'location_clean': row['location_clean'],
                'direction': row['direction_norm'],
                'spatial_quality': row['spatial_mapping_quality'],
            })
    overview_df = pd.DataFrame(overview_rows)

    # Cross-table: region × work_family
    if len(overview_df) > 0:
        cross_region_type = pd.crosstab(
            overview_df['region'], overview_df['work_family'],
            margins=True, margins_name='合计'
        )
        cross_region_type.to_csv(TAB / 'A_fault_overview_region_x_type.csv', encoding='utf-8-sig')
        log.info(f"  A. 故障总览表: {cross_region_type.shape} → {TAB / 'A_fault_overview_region_x_type.csv'}")

        # Also save detailed flat table
        overview_df.to_csv(TAB / 'A_fault_overview_detail.csv', index=False, encoding='utf-8-sig')
        log.info(f"  A. 故障明细表: {len(overview_df)} 行 → {TAB / 'A_fault_overview_detail.csv'}")

    # ── B. 热点区段清单 ──
    hotspots = results['dim2'].get('hotspots_df')
    if hotspots is not None and len(hotspots) > 0:
        # Sort by n_events descending
        hotspots_sorted = hotspots.sort_values(
            ['region', 'n_events', 'mileage_center_m'],
            ascending=[True, False, True]
        )
        # Add rank per region
        hotspots_sorted['rank_in_region'] = hotspots_sorted.groupby('region').cumcount() + 1
        hotspots_sorted.to_csv(TAB / 'B_hotspot_sections.csv', index=False, encoding='utf-8-sig')
        log.info(f"  B. 热点区段清单: {len(hotspots_sorted)} 条 → {TAB / 'B_hotspot_sections.csv'}")
    else:
        log.warning("  B. 热点区段清单: 无数据")

    # ── C. 事件-窗口映射表 ──
    vib_df = results['dim5'].get('vib_windows_df')
    if vib_df is not None and len(vib_df) > 0:
        # Reorder columns for readability
        col_order = [
            'location_clean', 'target_type', 'candidate_region', 'spatial_confidence',
            'date_start', 'date_end',
            'mileage_start_m', 'mileage_end_m', 'window_width_m',
            'directions', 'n_events',
            'pre30_LRV4306_passes', 'work_LRV4306_passes', 'post30_LRV4306_passes',
            'pre30_LRV4313_passes', 'post30_LRV4313_passes',
            'vibration_data_available', 'readiness',
            'type_of_work',
        ]
        available_cols = [c for c in col_order if c in vib_df.columns]
        remaining_cols = [c for c in vib_df.columns if c not in available_cols]
        vib_out = vib_df[available_cols + remaining_cols]

        # Split into tabs
        ready_df = vib_out[vib_out['readiness'] == 'ready'].copy()
        partial_df = vib_out[vib_out['readiness'] == 'partial'].copy()
        excluded_df = vib_out[vib_out['readiness'].str.startswith('excluded', na=False)].copy()

        vib_out.to_csv(TAB / 'C_event_vibration_windows_ALL.csv', index=False, encoding='utf-8-sig')
        ready_df.to_csv(TAB / 'C_event_vibration_windows_READY.csv', index=False, encoding='utf-8-sig')
        partial_df.to_csv(TAB / 'C_event_vibration_windows_PARTIAL.csv', index=False, encoding='utf-8-sig')

        log.info(f"  C. 事件-窗口映射表: {len(vib_out)} 条 → {TAB / 'C_event_vibration_windows_ALL.csv'}")
        log.info(f"     就绪 (ready): {len(ready_df)} 条")
        log.info(f"     部分 (partial): {len(partial_df)} 条")
        log.info(f"     排除: {len(excluded_df)} 条")
    else:
        log.warning("  C. 事件-窗口映射表: 无数据")


# ╔══════════════════════════════════════════════════════════════════╗
# ║  MAIN                                                           ║
# ╚══════════════════════════════════════════════════════════════════╝

def main():
    start_time = datetime.now()
    log.info("=" * 70)
    log.info("铁路轨道故障数据集 — 五维综合分析")
    log.info(f"启动时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    log.info("=" * 70)

    # Load
    events, campaigns, locations, mileage, region_lengths = load_data()

    results = {}

    # Dimension 1
    results['dim1'] = analyze_fault_types(events, campaigns)

    # Dimension 2
    results['dim2'] = analyze_regional_distribution(events, campaigns, mileage, region_lengths)

    # Dimension 3
    results['dim3'] = analyze_temporal_patterns(events)

    # Dimension 4
    results['dim4'] = analyze_frequency(events, campaigns, region_lengths)

    # Dimension 5
    results['dim5'] = analyze_activity(campaigns, events, mileage)

    # Outputs
    produce_outputs(events, campaigns, results)

    # Summary
    elapsed = (datetime.now() - start_time).total_seconds()
    log.info("=" * 70)
    log.info(f"分析完成! 耗时 {elapsed:.1f} 秒")
    log.info(f"图表输出: {FIG}")
    log.info(f"表格输出: {TAB}")
    log.info(f"日志文件: {LOG}")
    log.info("=" * 70)

    log.info("\n★ 关键结论:")
    log.info(f"  1. 最频发故障类型: {results['dim1']['work_family_counts'].index[0]} "
             f"({results['dim1']['work_family_counts'].iloc[0]}次)")
    log.info(f"  2. 最密集区域: Region {max(results['dim2']['region_density'], key=results['dim2']['region_density'].get)} "
             f"({results['dim2']['region_density'][max(results['dim2']['region_density'], key=results['dim2']['region_density'].get)]:.1f} 次/km)")
    log.info(f"  3. 复发率: {results['dim4']['recurrence_rate']:.1%} 的位置出现过同类型重复维护")
    ready_count = results['dim5']['readiness_counts'].get('ready', 0)
    log.info(f"  4. 可直接用于振动分析的事件: {ready_count} 个 campaign")
    log.info(f"  5. 年均故障频率: {results['dim4']['annual_rate']:.1f} 次/年")

    return results


if __name__ == '__main__':
    main()
