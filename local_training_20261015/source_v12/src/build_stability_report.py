"""Build source-backed v12 Chinese report and standalone scientific figures.

Reads completed prediction readback tables only; never fits models or changes
predictions. Final audit artifacts may be added before a final regeneration.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

METRICS=['pooled_AP','date_equal_weight_AP','date_decision_AP']
DRAWS=['b010_r2','b010_r3','b025_r1','b025_r2','b025_r3','b050_r1','b050_r2','b050_r3','b100_r1']
SHORT=['10% r2','10% r3','25% r1','25% r2','25% r3','50% r1','50% r2','50% r3','100%']
LABELS={'P00':'v11 reference','P01':'support sqrt','P02':'support linear','P03':'half date weight','P04':'record pair weight','P05':'hard clip 8','P06':'hard clip 4','P07':'asinh before scaling','P08':'shrinkage LDA','P09':'date centroids','P10':'112 unlabeled scaler*','P11':'112 unlabeled PCA90*','P12':'smooth worst-pair 0.5','P13':'smooth worst-pair 1','Q01':'support asinh on z','Q02':'soft clip 8','Q03':'date multiplier ensemble','Q04':'clip 8 + ensemble'}
CN={'P00':'v11原模型','P01':'日期数平方根收缩','P02':'日期数线性收缩','P03':'半日期权重','P04':'记录对等权','P05':'硬clip8','P06':'硬clip4','P07':'asinh后标准化','P08':'收缩LDA','P09':'日期质心','P10':'全112无标签尺度','P11':'全112无标签PCA90','P12':'最坏日期对0.5','P13':'最坏日期对1','Q01':'支持度asinh(z)','Q02':'softclip8','Q03':'日期乘数16成员','Q04':'clip8＋16成员'}


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def number(x, digits=6): return '' if pd.isna(x) else f'{float(x):.{digits}f}'
def md_table(headers, rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(str(v) for v in row)+'|' for row in rows])


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);a=p.parse_args()
    r=a.run_root.resolve();out=r/'reports';fig=r/'figures';data=out/'data'
    out.mkdir(exist_ok=True);fig.mkdir(exist_ok=True);data.mkdir(exist_ok=True)
    sources={}
    def jread(path):
        sources[path]=sha(r/path);return json.loads((r/path).read_text(encoding='utf-8'))
    def cread(path):
        sources[path]=sha(r/path);return pd.read_csv(r/path)
    frames=[];summaries=[];paired=[];groups=[]
    for rd in ['round1','round2']:
        receipt=jread(f'tables/{rd}/READBACK_RECEIPT.json')
        for file,h in receipt['output_sha256'].items(): assert sha(r/'tables'/rd/file)==h
        for bucket,name in [(frames,'per_draw_metrics'),(summaries,'stability_summary'),(paired,'paired_comparisons'),(groups,'full_date_direction_changes')]:
            d=cread(f'tables/{rd}/{name}.csv');d['round']=rd;bucket.append(d)
    allm=pd.concat(frames,ignore_index=True);s=pd.concat(summaries,ignore_index=True)
    pairs=pd.concat(paired,ignore_index=True);group=pd.concat(groups,ignore_index=True)
    assert len(allm)==324 and allm.trial_id.is_unique and allm.n.eq(251).all() and allm.positive.eq(160).all()
    assert allm.numerically_eligible.all() and allm.status.isin(['success','reused']).all()
    for d in [allm,s,pairs,group]:d['code']=d.method_id.str[:3]
    for d,name in [(allm,'ALL_324_FORMAL_RESULTS'),(s,'ALL_METHOD_STABILITY_SUMMARY'),(pairs,'ALL_324_PAIRED_RESULTS'),(group,'ALL_FULL_DATE_DIRECTION_CHANGES')]:d.to_csv(data/(name+'.csv'),index=False)
    chosen=allm[(allm.branch=='PARALLEL')&allm.code.isin(['P00','P05','P07','Q02','P10','P11'])].copy()
    chosen.to_csv(data/'SELECTED_ALL_MEMBERS.csv',index=False)
    codes=list(LABELS)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white','figure.facecolor':'white','axes.titleweight':'bold'})
    figure_files=[]
    def save(f,name):
        for ext in ['png','pdf']:
            path=fig/(name+'.'+ext);f.savefig(path,dpi=180,bbox_inches='tight');figure_files.append(str(path.relative_to(r)))
        plt.close(f)
    for branch in ['PARALLEL','RAW']:
        matrix=allm[allm.branch==branch].pivot(index='code',columns='draw_id',values='pooled_AP').loc[codes,DRAWS]
        matrix.to_csv(data/f'FIG1_{branch}_AP_MATRIX.csv')
        f,ax=plt.subplots(figsize=(12,10.4));im=ax.imshow(matrix.to_numpy(),aspect='auto',cmap='viridis',vmin=.55,vmax=1)
        ax.set_xticks(range(9),SHORT);ax.set_yticks(range(18),[k+' '+LABELS[k] for k in codes])
        for i in range(18):
            for k in range(9):
                value=matrix.iloc[i,k];ax.text(k,i,f'{value:.3f}',ha='center',va='center',fontsize=9,color='white' if value<.8 else '#17212a')
        ax.axvline(7.5,color='white',lw=2);ax.axhline(13.5,color='white',lw=2)
        ax.set_title(f'All fixed methods and training members — {branch}',pad=14)
        ax.set_xlabel('Fixed training-date subset (shared 251-record development evaluation)')
        cb=f.colorbar(im,ax=ax,pad=.02,fraction=.035);cb.set_label('Record pooled AP')
        f.text(.02,.01,'* P10/P11 use all 112 training-year records for unlabeled preprocessing.\nCells are not independent validations; 2015 was repeatedly used for development.',fontsize=9)
        f.tight_layout(rect=[0,.045,1,1]);save(f,f'01_{branch}_all_methods_AP')
    selected_codes=['P05','P07','Q01','Q02','Q03','Q04','P10','P11']
    fp,axs=plt.subplots(3,1,figsize=(12,14),sharex=True,constrained_layout=True)
    titles=['Record pooled AP delta','Date-equal record AP delta','Date-mean decision AP delta']
    maxabs=.30
    for metric,ax,title in zip(METRICS,axs,titles):
        mat=pairs[(pairs.branch=='PARALLEL')&pairs.code.isin(selected_codes)&(pairs.draw_id!='b100_r1')].pivot(index='code',columns='draw_id',values=metric+'_delta').loc[selected_codes,DRAWS[:-1]]
        mat.to_csv(data/f'FIG2_{metric}_LOW_BUDGET_DELTA.csv')
        im=ax.imshow(mat.to_numpy(),aspect='auto',cmap='PuOr',norm=TwoSlopeNorm(vmin=-maxabs,vcenter=0,vmax=maxabs))
        ax.set_yticks(range(len(selected_codes)),[k+' '+LABELS[k] for k in selected_codes]);ax.set_title(title,pad=8)
        for i in range(len(selected_codes)):
            for k in range(8):
                v=mat.iloc[i,k];ax.text(k,i,f'{v:+.3f}',ha='center',va='center',fontsize=9,color='white' if abs(v)>.18 else '#17212a')
    axs[-1].set_xticks(range(8),SHORT[:-1]);axs[-1].set_xlabel('Same training members and evaluation records; no confidence intervals')
    fp.colorbar(im,ax=axs,shrink=.85,label='AP difference from same-input v11 member')
    save(fp,'02_low_budget_three_metric_deltas')
    fc,ax=plt.subplots(figsize=(11,10.2));par=s[s.branch=='PARALLEL'].set_index('code').loc[codes]
    y=np.arange(len(codes));ax.hlines(y,par.low_AP_median,par.full_AP,color='#b9bec4',lw=1.5)
    ax.scatter(par.low_AP_median,y,color='#b46c19',marker='s',s=44,label='Median of 8 low-budget draws')
    ax.scatter(par.full_AP,y,color='#195a91',marker='o',s=44,label='Full-budget AP')
    ax.axvline(160/251,color='#777777',ls='--',lw=1,label='Constant 160/251')
    ax.set_yticks(y,[k+' '+LABELS[k] for k in codes]);ax.invert_yaxis();ax.set_xlim(.55,1.0);ax.set_xlabel('Record pooled AP (focused axis 0.55–1.00)')
    ax.set_title('Full-budget performance and low-budget median: trade-offs')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.065),ncol=1,fontsize=9);ax.grid(axis='x',color='#e6e8eb',lw=.6);fc.tight_layout();save(fc,'03_full_vs_low_budget_tradeoffs')
    damage=group[(group.branch=='PARALLEL')&(group.group_kind=='calendar_date')&group.code.isin(['P05','P07','Q02'])].copy()
    dates=sorted(damage.group.unique());mat=damage.pivot(index='group',columns='code',values='AP_contribution_delta').loc[dates,['P05','P07','Q02']]
    populations=damage.groupby('group')[['n','positive']].first();mat.to_csv(data/'FIG4_ALL_56_DATE_AP_CONTRIBUTIONS.csv')
    fd,ax=plt.subplots(figsize=(9.3,16));limit=max(.01,float(np.max(np.abs(mat.to_numpy()))))
    im=ax.imshow(mat.to_numpy(),aspect='auto',cmap='PuOr',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit))
    ax.set_yticks(range(56),[f'{date}  n={int(populations.loc[date,"n"]):2d} y={int(populations.loc[date,"positive"]>0)}' for date in dates],fontsize=9)
    ax.set_xticks(range(3),['P05 hard clip8','P07 asinh','Q02 soft clip8'])
    for i in range(56):
        for k in range(3):
            v=mat.iloc[i,k];ax.text(k,i,f'{v:+.4f}',ha='center',va='center',fontsize=8,color='white' if abs(v)>.6*limit else '#17212a')
    ax.set_title('All 56 dates: contributions to the pooled AP difference',pad=12)
    cb=fd.colorbar(im,ax=ax,pad=.03,fraction=.04);cb.set_label('Contribution difference vs v11 full budget')
    fd.text(.02,.006,'Negative-only dates have zero positive AP contribution; their ranking burden remains in the full tables.\nDate labels are diagnostics, never model inputs. No date-specific corrections.',fontsize=9)
    fd.tight_layout(rect=[0,.035,1,1]);save(fd,'04_all_dates_damage')
    damage_summ=[]
    for (code,branch),g in group[group.group_kind=='calendar_date'].groupby(['code','branch']):
        damage_summ.append({'code':code,'branch':branch,'positive_dates_harmed':int(((g.positive>0)&(g.AP_contribution_delta < -1e-12)).sum()),
         'positive_dates_improved':int(((g.positive>0)&(g.AP_contribution_delta>1e-12)).sum()),'AP_delta':float(g.AP_contribution_delta.sum()),
         'negative_dates_top26_increased':int(((g.positive==0)&(g.negative_top26_delta>1e-12)).sum())})
    damage_summ=pd.DataFrame(damage_summ);damage_summ.to_csv(data/'FULL_DATE_DAMAGE_SUMMARY.csv',index=False)
    # Final reproducibility is read only after the independently selected runs exist.
    reproduce=[]
    for code in ['P05','P07']:
        path=f'trials/REPRO_A_{code}_PARALLEL_b100_r1.json'
        if (r/path).exists():
            t=jread(path);parent=jread(f'trials/A_{code}_PARALLEL_b100_r1.json')
            pp=cread(t['prediction_file']);bp=cread(parent['prediction_file'])
            assert np.array_equal(pp.variant_id,bp.variant_id) and np.array_equal(pp.label,bp.label)
            reproduce.append({'trial_id':t['trial_id'],'status':t['status'],'max_abs_score_difference':float(np.max(np.abs(pp.score-bp.score))),
                              'bitwise_equal_scores':bool(np.array_equal(pp.score,bp.score)),'AP':t['metrics']['pooled_AP']})
    pd.DataFrame(reproduce).to_csv(data/'SELECTED_REPRODUCTION.csv',index=False)
    general=jread('generalization/GENERALIZATION_RECEIPT.json')
    ledger=[json.loads(x) for x in (r/'fit_ledger.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    sources['fit_ledger.jsonl']=sha(r/'fit_ledger.jsonl')
    kinds=Counter(e['kind'] for e in ledger)
    pd.DataFrame([{'kind':k,'fit_calls':v} for k,v in kinds.items()]).to_csv(data/'FIT_COST_BY_KIND.csv',index=False)
    trials=[json.loads(p.read_text(encoding='utf-8')) for p in (r/'trials').glob('*.json')]
    statuses=Counter(t['status'] for t in trials)
    final_rows=allm[(allm.branch=='PARALLEL')&(allm.draw_id=='b100_r1')].set_index('code')
    selected=['P00','P05','P07','Q01','Q02','Q03','Q04','P10','P11']
    main_table=md_table(['方案','记录AP','ROC-AUC','日期等权AP','日期决策AP','前26负权重'],[[k+' '+CN[k]]+[number(final_rows.loc[k,m]) for m in ['pooled_AP','ROC_AUC','date_equal_weight_AP','date_decision_AP','top26_negative_weight']] for k in selected])
    whole_table=md_table(['方法','并行完整AP','低预算最小/中位AP','低预算升/降','RAW完整AP'],[[k+' '+CN[k],number(par.loc[k,'full_AP']),number(par.loc[k,'low_AP_min'])+' / '+number(par.loc[k,'low_AP_median']),str(int(par.loc[k,'pooled_AP_improved']))+' / '+str(int(par.loc[k,'pooled_AP_worsened'])),number(s[(s.code==k)&(s.branch=='RAW')].full_AP.iloc[0])] for k in codes])
    member_pivot=chosen.pivot(index='draw_id',columns='code',values='pooled_AP').loc[DRAWS,['P00','P05','P07','Q02','P10','P11']]
    member_table=md_table(['训练成员','v11','P05 clip8','P07 asinh','Q02 softclip8','P10额外无标签','P11额外无标签PCA'],[[SHORT[i]]+[number(v) for v in member_pivot.loc[d]] for i,d in enumerate(DRAWS)])
    harm_table=md_table(['方法','下降正日期数','改善正日期数','整体AP差'],[[k,int(damage_summ[(damage_summ.code==k)&(damage_summ.branch=='PARALLEL')].positive_dates_harmed.iloc[0]),int(damage_summ[(damage_summ.code==k)&(damage_summ.branch=='PARALLEL')].positive_dates_improved.iloc[0]),number(damage_summ[(damage_summ.code==k)&(damage_summ.branch=='PARALLEL')].AP_delta.iloc[0])] for k in ['P05','P07','Q02','Q03','Q04']])
    repro_sentence='；'.join(f"{t['trial_id']}：AP {t['AP']:.15f}，最大评分差 {t['max_abs_score_difference']:.3g}，逐位相同={t['bitwise_equal_scores']}" for t in reproduce) or '复训收据待接入；不可提前声称通过'
    extra_general=''
    candidate_stress='generalization/final_candidates/RECEIPT.json'
    if (r/candidate_stress).exists():
        stress=jread(candidate_stress)
        assert stress['new_candidate_score_rows']==288 and stress['all_saved_score_rows']==432 and stress['prediction_readback_passed']
        findings=r/'generalization/final_candidates/FINDINGS_CN.md';sources[str(findings.relative_to(r)).replace('\\','/')]=sha(findings)
        extra_general='''
随后将最终P05/P07接入同一缓存，新增288个评分，连同v11共432个评分均回读，无新波形读取或fit。结果并未显示全面稳健：clip8在8个增益条件的最大归一化评分变化都略增，全通道0.02090060、单通道0.10242935，但最低排序Spearman从0.979021升至0.986014；asinh在8条件中6增2减，全通道最坏0.03935304约为v11的1.89倍，单通道0.10421955。两个方向各6条也都有敏感性，clip8方向1/2最大变化0.102429/0.096924，asinh为0.104220/0.103668。三模型极性翻转均不变，不能说跨方向泛化已通过。裁剪使变换值≤8是算法定义，不证明原始域偏移消除。来源：`generalization/final_candidates/FINDINGS_CN.md`、`MODEL_COMPARISON.csv`和`RECEIPT.json`。
'''
    accounting=None
    if (r/'audit/FINAL_FIT_ACCOUNTING_v2.json').exists():accounting=jread('audit/FINAL_FIT_ACCOUNTING_v2.json')
    for audit_path in ['audit/FINAL_TABLES_INDEPENDENT_AUDIT.json','audit/FINAL_REPRODUCTION_AUDIT.json','audit/FINAL_INPUT_IMMUTABILITY.json','audit/portable_reproduction/PORTABLE_REPRODUCTION_INDEPENDENT.json']:
        if (r/audit_path).exists(): jread(audit_path)
    if accounting is not None:
        assert accounting['status']=='passed' and accounting['main_fit_calls']==len(ledger)
        assert accounting['total_actual_fit_calls_across_scopes']==1708
    portable_text='独立新目录交付入口复训的额外调用另见最终账本；当前报告未将其计入主运行1704。'
    if accounting is not None:
        portable_text='独立新目录交付入口又复训P05/P07且逐位相同，另增加4次fit，总计1708。入口最初预算guard中断及一条修复命令语法错误均保留；恢复没有重复已成功fit。主运行1704与入口4分开记录，见 `audit/FINAL_FIT_ACCOUNTING_v2.json`。'
    direction=group[(group.branch=='PARALLEL')&(group.group_kind=='direction')&group.code.isin(['P05','P07','Q02'])]
    direction_table=md_table(['方案','方向','记录/正例','全局AP贡献差','平均名次变化'],[[d.code,d.group,f'{int(d.n)}/{int(d.positive)}',number(d.AP_contribution_delta),number(d.mean_rank_change,3)] for d in direction.itertuples()])
    report=f'''# v12 研究交接报告：低预算稳定性、受损日期与泛化边界

## 结论先行

本轮完成18个固定处理/学习规则×2种输入×9个训练成员，共 **324个正式比较单元**，保存并回读全部预测，不将其称作324种算法。没有新方法超过v11完整预算记录AP **0.9588539637327398**；因此继续保留v11为开发期最高分模型，未宣布“进一步逼近1”已达成。

新增两个重点候选各有明确用途：**P05 clip8**在完整AP仍高于0.95时，提高低预算AP中位数；**P07 asinh**在8个低预算成员的三个AP口径全部改善，但完整预算明显下降。二者是稳定性—性能取舍证据，不是新的全条件赢家。所有未获益方案、受损日期、额外无标签条件和集成成本均保留。

## 1. 数据、事件、任务与输入保持不变

任务为Region5 Denise—Glenbury整段振动通行记录与已观察捣固安排日期±60天的弱关联。正例不等于已确认损伤；阴性不等于健康；完整记录统计是离线输入。

训练2014年112条、91正例、32日期；开发评价2015年251条、160正例、56日期，其中36正日期、20负日期。同日标签相同。v1至v12已经多次利用2015模型成绩作开发选择，全部数字持续标为开发性结果。主指标始终为251条记录pooled AP，常数为 **160/251=0.6374501992031872**。

输入完全复用v11核验矩阵：RAW136=F13通道能量关系49维＋F16数字频带能量69维＋F18谱变化18维；PARALLEL追加逐记录PCA_COMPONENT相同136维，原272坐标在原模型训练侧数值筛查后保留271维。频率使用cycles/sample，PCA仅是记录内数据自适应投影，不能称为已验证的车辆—轨道物理分离。禁止M、stored_acc_samp、事件号、维修日期和文件名日期作为预测器。

stored_acc_samp上游仍未闭合；旧数值放大诊断继续有效。本轮没有重新引入该字段或它的显式代理，也没有以异常元信息提高分数。

## 2. 本轮实际完成的工作及选择历史

先复核v11包、251记录键、标签和9原成员预测，独立诊断训练日期覆盖、波形身份、训练矩阵秩和尺度外推。R1冻结14方法×2输入×9成员，R2依据已完成R1结果再冻结4方法×2输入×9成员。两轮均全部执行，不因中途下降而删除方案。R2结束后停止追加搜索，选择P05/P07作新代表复训；保留v11完整预算最佳，不重写旧结果。

R1检验：日期支持正则、uniform/half/date-equal权重、硬clip8/4、asinh、收缩LDA、日期质心、全训练期无标签尺度/PCA、平滑最坏日期对损失。

R2实际定义：Q01是 `alpha=max(0,1-D/32)`、`asinh(alpha*z)/alpha`（alpha=0为原z），**不是**P07的原特征asinh后标准化，也不是R1复盘中提出的两种z线性混合建议；最终以冻结协议为准。Q02为 `8*tanh(z/8)`。Q03/Q04为训练日期正乘数16成员集成，Q04额外使用硬clip8；保留全部记录，两输入/两算法共用预生成乘数，记录对权重归一为均值1，成员评分尺度仅用训练侧估计。该集成不是subbagging，也不构成16份独立验证。

完整协议见 `PROTOCOL_FREEZE.json`、`protocol/ROUND1_STABILITY_FREEZE.json`、`protocol/ROUND2_STABILITY_FREEZE.json`。所有变更及其开发选择依据可追溯。

## 3. 固定251记录的完整预算结果

{main_table}

来源：`reports/data/ALL_324_FORMAL_RESULTS.csv`，其上游是两轮磁盘预测回读表。P00/P01/P02/P10以及Q01在完整预算数学上恢复原模型的重复值不属于多次新证据。RAW分支在本轮使用与并行模型相同的固定参数，其0.882849不是v11另行选参后的最佳RAW 0.948357591；不能混淆这两种参照。所有分数是排序分数，不能称为校准维修概率；AP不是准确率。

![完整预算与低预算取舍](../figures/03_full_vs_low_budget_tradeoffs.png)

## 4. 低预算逐成员结果，保留全部成员与失败

{member_table}

P05相对同成员v11：8个低预算记录AP **6升2降**，最小AP0.620533相对0.611139，中位0.857756相对0.717128；完整AP从0.958854降至0.954072。P07的8个低预算三种AP口径均提高，最小记录AP0.640606略高于常数，但完整AP降至0.885528。Q02低预算7升1降、完整0.952848，最小只有0.612090；不能只引用其中位数0.862877而隐藏最差成员。

最少类别覆盖仍是结构性问题：25% r1只有2014-03-28一个负日期/两负记录，10%两个成员分别只有1个负日期或1个正日期。271输入在低预算训练秩7–69，不可能通过生成更多正负记录对变成更多独立事件。最差成员的恢复与独立泛化不是同一件事。

P10/P11使用全部112条2014记录作无标签尺度/PCA，增加了标注成员之外的信号信息，必须单列。P11对25% r1达到0.830347，但并行完整AP降至0.824703；不得只选这个获益成员作为同信息条件下模型胜出的证据。原单类成员不补抽，完整预算重复成员别名不重复训练。

![三种AP口径的全部低预算差值](../figures/02_low_budget_three_metric_deltas.png)

## 5. 全部方案范围与负结果

{whole_table}

R1加强正则的两种规则均使并行输入7/8低预算下降；日期等权转为记录等权，完整AP降至0.875310且低预算多数下降；收缩LDA、日期质心和最坏日期对损失没有形成全条件收益。R2集成也没有提高完整AP：Q03为0.929270，Q04为0.916495，额外计算成本不能被忽略。全部算法仍只使用同一2015开发资料，不能因尝试多而提高证据独立性。

![全部并行输入方法与成员](../figures/01_PARALLEL_all_methods_AP.png)

![全部RAW方法与成员](../figures/01_RAW_all_methods_AP.png)

## 6. 受损日期、方向与排序负担

{harm_table}

以上是相对v11完整预算的36个正日期AP贡献分解，正/负记录总体保持不变。P05在09-25与12-04贡献进一步下降约0.000599302、0.001600992；P07在这两天改善约0.001241718、0.000920383，却让另外17个正日期贡献下降，整体AP显著减少。这证明“修好了两个被点名的日期”不等于整体任务变好。

所有56个日期均在图和CSV中呈现，不只列有利日。纯负日期的正例AP贡献为0，其排序影响仍通过全人口AP和前26负记录权重反映；不能把0贡献理解为这些日期无关。多数完整预算模型前26负权重仍为0，AP却不同，说明只看最高分26条也会遗漏其余排序损害。方向结果与逐记录变化均保留在完整表中；平均名次、AP贡献和方向内AP不是同一指标。

{direction_table}

上表平均名次变化为候选名次−v11名次，混合正负记录，仅描述排序位移；它本身不能评价方向健康/故障准确性。全局AP贡献按方向分解，并非方向内单独AP。

![全部56日期损伤](../figures/04_all_dates_damage.png)

评价日期只用于以上诊断；没有按09-25或12-04加特殊变换、调阈值或删记录。

## 7. 复现、核验与计算成本

{repro_sentence}。

正式表324格全部成功回读。当前原始trial收据共{len(trials)}份，状态计数为{dict(statuses)}；实际主运行fit账本共 **{len(ledger)}次调用**，分项为{dict(kinds)}。其中集成成员是内部基础模型，不能仅按72个R2输出低估拟合次数。正式格、工程pilot和最终复训分开登记，回读/绘图不增加模型fit。{portable_text}

核验包括记录键唯一与固定人口、160正例、有限评分、预测SHA、保存模型重载、训练输入范围、参数及成员一致性、优化KKT和指标绝对容差1e-12。独立审计从保存预测复算全部324格、36个“处理规则×输入”摘要、9036条记录变化及2088个日期/方向汇总，见 `audit/FINAL_TABLES_INDEPENDENT_AUDIT.json`。全部已训练模型数值合格；审计修复记录与工程失败日志保留，没有把解析错误写成模型性能差。图表直接由回读表生成，逐图数据另存 `reports/data/`，无伪独立置信区间。

环境保持既有隔离环境：Python3.13.7、NumPy2.5.3、SciPy1.18.1、pandas2.2.3、scikit-learn1.9.1，2计算线程。绘图仅用于报告，不改变模型环境或预测。冻结v11及原始数据均只读。

## 8. 独立批次与跨区域：实际推进了什么

同任务状态仍为 **confirmation_inputs_missing**，新增独立确认模型fit=0、确认预测=0，不能宣称达到泛化目标。

本轮限定复核31个关键输入和53个既有来源SHA，未发现能闭合确认标签的新资料。Region5 2016有89条源记录/13日期，仍缺2015-11-12至2016-07-05的完整日志覆盖证据；不能默认全负。Region2 frog更换不是捣固；Region8缺权威维修资产映射；LRV4313缺传感器轴向/安装语义映射。

实际读取12条2016记录（Region2/5/8各4条）、36波形、205589712字节，按冻结条件计算完整RAW136/PCA136和12种原始/增益/符号扰动，共144组输入及v11冻结评分。无新增模型或Scaler拟合；记录内协方差分解另计。36波形数值SHA与已暴露455条无副本，pass/GPS/采集组/源键也无交集；但6条存在日期层面的全类型保守候选事件交集，不能忽略。

原始目标最大|z|为30.149，训练最大9.258；Region8一条约30.63%坐标超训练最小—最大范围。全通道±10%增益最大评分变化为训练评分标准差的0.020848，单通道为0.102239；符号翻转评分不变符合能量/谱功率性质，不代表通道置换、速度或采样误差均稳健。没有真值，故不计算跨区域AP或性能下降率。{extra_general}

新查公开CITEF波磨库（2025）并实际读取官方元数据及README；虽有4kHz采样说明，但缺逐段波磨/健康真值及可隔离地点，不能把其采样率移植到Region5。2026年五座铁路桥数据是桥梁结构监测，任务不同。旧Rail-VIVID结果已参与v11开发，本轮没有把它再次当成未触碰确认集。所有来源、权限和失败检索在 `generalization/` 保留。

## 9. 文献与方法对应

- [Soloff等，JMLR 2024：Bagging Provides Assumption-free Stability](https://jmlr.org/papers/v25/23-0536.html)：支持研究训练扰动稳定性的动机，不保证日期乘数排序集成提高AP。本次不是该文精确复现。
- [Rubin，1981：Bayesian Bootstrap](https://projecteuclid.org/journals/annals-of-statistics/volume-9/issue-1/The-Bayesian-Bootstrap/10.1214/aos/1176345338.full)与[Newton、Raftery，1994：Weighted Likelihood Bootstrap](https://doi.org/10.1111/j.2517-6161.1994.tb01956.x)：正乘数重加权的思想来源；本项目日期分组/pair-loss/elastic-net/评分标准化为启发式改造，不据此构造后验置信区间。
- [Ledoit、Wolf，2004](https://doi.org/10.1016/S0047-259X(03)00096-4)与[scikit-learn预处理文档](https://scikit-learn.org/stable/modules/preprocessing.html)：训练侧收缩和尺度对照依据，没有铁路物理正确性保证。
- [CITEF官方数据](https://zenodo.org/records/16569018)、[2026桥梁同步振动](https://zenodo.org/records/19046962)：本轮核实来源，当前均未成为本任务确认数据。

具体已读范围、未读正文/许可与失败请求分别在 `diagnosis/DIAGNOSIS_AND_METHODS_CN.md`、两轮复盘和 `generalization/PUBLIC_SEARCH_LOG.md` 中，不编造DOI、代码许可或实测故障证据。

## 10. 决策与下一轮唯一优先项

本轮保留v11为完整预算最高分模型；P05作为兼顾full>0.95和低预算中位数的候选，P07作为明确小预算优先但牺牲full的候选。没有一个新方法解决所有预算、所有日期。停止对2015继续无限搜索。

优先补齐未参与选择的同传感器新批次：真实采集日期、完整前后±60天安排/执行/取消日志、权威资产范围、传感器与sa生成说明、完整事件/来源副本隔离。取得后先冻结真实人口、标签、预测单位、v11/P05/P07及固定强对照，再一次执行；无论升降都保存。跨区域任务不同则另立任务，不能接在Region5 AP提升曲线上。

完成事项：324格正式开发比较、两轮复盘、全部成员/日期分析、代表复训、实际无标签跨区域扰动、公开来源资格核查与交接材料。仍缺：同任务独立确认和物理缺陷真值。当前论文可主张“弱维修安排标签下的小样本稳定性与条件收益边界”，不能写成事故识别准确率或跨线路故障诊断已确认。
'''
    (out/'FINAL_REPORT_CN.md').write_text(report,encoding='utf-8')
    facts={'formal_trials':324,'round1':252,'round2':72,'readbacks':324,'old_best_AP':.9588539637327398,'new_best_full_exceeds_old':False,
      'selected_new_representatives':['P05_clip8','P07_asinh'],'selected_reproduction':reproduce,'trial_receipts':len(trials),'statuses':dict(statuses),
      'actual_fit_calls':len(ledger),'fit_kinds':dict(kinds),'same_task_confirmation_status':general['status'],'confirmation_predictions':0,
      'table_sources_sha256':sources,'generator_sha256':sha(Path(__file__)),'figures':figure_files,
      'source_read_only':all(sha(r/p)==h for p,h in sources.items()),'output_sha256':{str(p.relative_to(r)).replace('\\','/'):sha(p) for p in list(data.glob('*.csv'))+[out/'FINAL_REPORT_CN.md']+[r/x for x in figure_files]}}
    (out/'REPORT_GENERATION_RECEIPT.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:facts[k] for k in ['formal_trials','trial_receipts','actual_fit_calls','source_read_only']}))


if __name__=='__main__': main()
