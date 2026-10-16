"""Offline interactive result page and a compact Chinese evidence report."""
from pathlib import Path
import html
import json

import pandas as pd
from plotly.offline import get_plotlyjs


BRANCHES = {
    'absolute': '绝对特征 · 逻辑回归',
    'absolute_plus_relative': '绝对 + 趟内相对 · 逻辑回归',
    'position_history': '位置历史参照',
}
VERSIONS = {
    'v0': 'v0 · 逐记录的原始前后差',
    'v1': 'v1 · 施工阶段 + 同趟参照',
    'v2': 'v2 · 空间质量筛选 + 同期作业排除',
}


def write_summary(payload, path):
    audit = payload['audit']
    learning = pd.DataFrame(payload['label_budget'])
    full = learning[learning.date_budget == learning.date_budget.max()].groupby('branch')[['average_precision', 'roc_auc']].mean()
    coverage_rows = []
    for version, data in payload['versions'].items():
        coverage = pd.DataFrame(data['coverage'])
        count = int(coverage.eligible.sum())
        coverage_rows.append(f"| {version} | {len(payload['campaigns'][version])} | {count}/{len(coverage)} | {coverage.loc[coverage.eligible, 'unit_id'].nunique()} |")
    metric_rows = [f"| {BRANCHES[branch]} | {row.average_precision:.4f} | {row.roc_auc:.4f} |" for branch, row in full.iterrows()]
    reliable = pd.DataFrame(payload['versions']['v2']['coverage'])
    unavailable = reliable.loc[~reliable.eligible]
    excluded = [f"- {row.unit_id}，方向 {row.direction}：原始可用前期 {row.available_pre_dates} 个日期、后期 {row.available_post_dates} 个日期；共同空间块与参照匹配后前期 {row.pre_dates}、后期 {row.post_dates}；{row.reason}。" for row in unavailable.itertuples()]
    campaigns = payload['campaigns']['v1']
    campaign_rows = [f"| {u['unit_id']} | {u['start']}—{u['end']} | {u['record_count']} | {u['lo']:.0f}—{u['hi']:.0f} m |" for u in campaigns]
    curve_rows = []
    for (budget, branch), group in learning.groupby(['date_budget', 'branch']):
        curve_rows.append(f"| {budget} | {BRANCHES[branch]} | {group.average_precision.mean():.4f} | {group.average_precision.min():.4f}—{group.average_precision.max():.4f} |")
    text = f"""# 路线二 Demo：首版与两轮方法迭代

日期：{payload['config']['report_date']}。真实数据的探索性运行，原有冻结实验保持不变。

## 当前产出

- 可离线打开的交互结果页 `demo.html`：可切换版本、施工阶段、数值方向与特征。
- Python 分析脚本、Notebook、逐记录/逐阶段覆盖表与效应表、少标签日期清单及开发预测。
- 所有输入为只读，输出写入新运行目录；运行清单记录输入、代码和产物哈希。

## 首要发现：记录数量不能直接作为案例数

在 {audit['analysis_windows']:,} 个 2014/2015 窗口、{audit['analysis_passes']} 趟车中，候选表含 {audit['tamping_candidate_records']} 条 Region 5 捣固相关记录。
按空间重叠及相隔不超过 30 天的传递关联，这些记录被合为 {len(campaigns)} 个施工阶段；它们仍是工作性分组，尚未证明相互独立。

| 阶段 | 起止日期 | 记录数 | 候选作用范围 |
|---|---|---:|---|
{chr(10).join(campaign_rows)}

## 已完成的迭代

v0 使用单条候选记录，以起始日期前、结束日期后的固定观察区间比较原始特征；邻近记录可能重复描述同一施工过程。

v1 将相关记录合为施工阶段。目标窗口完整落在扩展作用范围内；参照窗口与该范围相距至少 300 m，并排除观察期内所有已映射作业的重叠范围。目标与参照使用同一趟车，按 250 m 空间块汇总，仅比较前后均有覆盖的空间块，最后按采集日期汇总。效应是“后期目标减参照”减“前期目标减参照”。

v2 仅保留空间映射标记为 `corridor_same_region_candidate` 的捣固记录；重新分组，并排除目标窗口在其他已映射作业日期前后 3 天内的重叠观测。筛选依据是数据质量，不是变化方向或模型分数。v1 与 v2 的作用范围可能不同，不能将效应差异全部归因于去混杂。

| 版本 | 分析单位数 | 有前后覆盖的单位×方向 | 至少一个方向可分析的单位数 |
|---|---:|---:|---:|
{chr(10).join(coverage_rows)}

固定规则：前期为起始日前 60 至 7 天，后期为结束日后 7 至 60 天；每侧至少两个日期。所有不满足覆盖的阶段都保留在覆盖表中，没有为获得结果延长观察期。

## 覆盖不足的阶段

{chr(10).join(excluded) if excluded else '当前筛选阶段均有最低覆盖。'}

“无共同空间块”可能同时反映后期无观测或共同覆盖不足，需结合逐阶段日期查看。不能将覆盖不足解释为“维修没有效果”。

## 少标签开发演示

标签预算以完整采集日期为单位，不是独立故障事件。2014 年有 {audit['training_dates']} 个标注日期，2015 年全部窗口固定用于开发评价。三个抽样方案共用成对的日期预算，随预算增加采用嵌套日期集；抽样保证训练数据含两个标签。逻辑回归固定 C=1，使用九个预先选定的幅值、峰值因子和耳蜗通道 RMS 特征，不调参。

日期拥有相等总权重，类别由分类器平衡；缺失填补与标准化只在有标签训练子集拟合。趟内相对特征使用完整趟车的无标签中位数，是离线整趟分析。位置历史只根据同一日期预算的 2014 标签构造，未见位置回退至该训练子集正例比例。

| 标注日期数 | 分支 | 平均开发 AP | 三次日期抽样的 AP 范围 |
|---:|---|---:|---|
{chr(10).join(curve_rows)}

全日期训练时三个抽样对应同一批训练数据，结果重复不是三次独立稳定性证据。全预算结果如下。

| 分支 | 开发 AP | ROC-AUC |
|---|---:|---:|
{chr(10).join(metric_rows)}

该低维逻辑回归与历史 846 维 XGBoost 不是容量匹配的对照，不能据此宣称已取代冻结方法。2015 年已经参与开发，这些数字也不是新确认结果。

## 如何读事件效应

所有效应基于自然对数特征。原始分支的 exp(效应) 是后期/前期的特征几何比例；参照调整分支则是目标/参照比例的前后变化。数值降低不自动表示轨道改善，变化方向还需结合维修机理与实际检查。

日期重采样区间只有两侧各至少四个日期时才计算。它只描述当前阶段、当前方向内的条件性不确定性，假设同阶段内日期可交换；并未处理所有时间自相关，不能作为跨维修事件的置信区间。两个方向不构成两个独立维修案例。当前 demo 不给跨事件显著性结论。

## 下一轮迭代重点

1. 核实数字方向 1/2 与维修日志 inbound/outbound 的映射；当前仅按数字方向分层，没有断言在同一作业轨道上。
2. 补充可靠速度和环境协变量，再对可比较日期进行匹配；同趟参照只能扣除共享变化，不能消除所有运行与位置差异。
3. 人工核验施工阶段、空间范围及同期其他作业，优先补齐覆盖不足阶段的前后观测和完整日志。
4. 扩充独立事件后开展留事件评价，届时再学习原型或分层变化模型；目前不把少标注日期学习曲线包装为少事件泛化。

## 数据处理边界

- 2013/2016 共 {audit['excluded_windows_missing_log_years']:,} 个窗口未进入本轮，因为已有清单缺少完整目标维修日志。
- 耳蜗 `ce` 列在原提取代码中为通道 RMS，不是能量；本 demo 使用通道 RMS 均值，并正确标注。
- 非正或非有限特征保留为缺失值，并在审计中计数，没有为取对数虚构正值。
- 参照只是在候选表里没有已知同期映射作业，不能据此认定健康；空间映射质量仍需实际核验。
- 当前输出用于方法演示、案例诊断与下一步取数决策，不支持真实缺陷检测、因果维修效应或独立确认性能结论。
"""
    Path(path).write_text(text, encoding='utf-8')


def build_dashboard(payload, path):
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace('</', '<\\/')
    template = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>路线二 · 小样本轨道振动 Demo</title>
<style>
:root{--ink:#18352f;--green:#1b6b58;--muted:#697a72;--paper:#f6f8f4;--line:#dce4dc;--amber:#a96726;--blue:#447599}
*{box-sizing:border-box}body{margin:0;color:var(--ink);font:15px/1.65 "Microsoft YaHei",system-ui,sans-serif;background:var(--paper)}
main{max-width:1280px;margin:auto;padding:38px 30px 70px}.eyebrow{font:12px/1.2 monospace;color:var(--green);letter-spacing:2px;text-transform:uppercase}
h1{font-size:38px;line-height:1.3;letter-spacing:-1px;margin:15px 0 14px}h2{font-size:22px;margin:0 0 14px}h3{font-size:16px;margin:0 0 8px}.intro{max-width:820px;color:var(--muted);margin:0 0 24px}
.badge{font-size:12px;padding:5px 10px;border-radius:30px;background:#e7eee8;display:inline-block;margin:0 6px 8px 0}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:24px 0}.stat{background:#fff;border:1px solid var(--line);border-radius:14px;padding:20px}.stat strong{font-size:30px;display:block;font-weight:600}.stat span{font-size:13px;color:var(--muted)}
.tabs{display:flex;gap:8px;border-bottom:1px solid var(--line);margin-bottom:20px;padding-bottom:12px;flex-wrap:wrap}button{cursor:pointer;font:inherit;border:1px solid var(--line);border-radius:9px;background:#fff;padding:8px 16px;color:var(--ink)}button.active{background:var(--green);color:#fff;border-color:var(--green)}
.panel{display:none}.panel.active{display:block}.card{background:#fff;border:1px solid var(--line);border-radius:15px;padding:24px;margin-bottom:18px}.controls{display:flex;flex-wrap:wrap;gap:15px;margin:16px 0}label{font-size:12px;color:var(--muted);display:flex;flex-direction:column;gap:5px}select{min-width:150px;padding:10px;border:1px solid var(--line);border-radius:8px;color:var(--ink);background:#fff;font:14px "Microsoft YaHei",sans-serif}#feature{min-width:280px}
.note{font-size:13px;color:var(--muted)}.callout{background:#eef4ee;border-left:3px solid var(--green);padding:12px 16px;margin:14px 0;color:#36574a}.warning{border-left-color:var(--amber);background:#fbf2e7;color:#805729}.split{display:grid;grid-template-columns:1fr 1fr;gap:18px}.split>div{min-width:0}.plot{height:360px;width:100%;min-width:0;overflow:hidden}.plot.tall{height:440px}.tablewrap{overflow-x:auto;max-width:100%}table{border-collapse:collapse;width:100%;font-size:13px;text-align:left}th{background:#f0f4ef;color:#617268;font-weight:500}th,td{padding:11px;border-bottom:1px solid var(--line);white-space:nowrap}.good{color:var(--green)}.bad{color:var(--amber)}.timeline{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.step{border-top:3px solid var(--green);padding:17px;background:#f5f7f3;border-radius:0 0 10px 10px}.step p{font-size:13px;color:var(--muted)}footer{font-size:12px;color:var(--muted);margin-top:25px}a{color:var(--green)}ul{padding-left:21px}.formula{font-family:monospace;background:#f0f4ef;padding:15px;border-radius:8px;font-size:13px;overflow-wrap:anywhere}
@media(max-width:800px){main{padding:24px 15px}h1{font-size:28px}.stats{grid-template-columns:repeat(2,1fr)}.split,.timeline{grid-template-columns:1fr}.card{padding:17px}.controls{gap:10px}select,#feature{min-width:180px;max-width:90vw}}
</style><script>__PLOTLY__</script></head>
<body><main>
<div class="eyebrow">Route 02 / Small-sample railway study</div>
<h1>从维修记录，走向可比较的案例</h1>
<p class="intro">真实振动数据的首版演示与两轮方法迭代。先检查独立案例与前后覆盖，再观察同趟参照调整后的变化；同时比较少量标注日期下的简单模型。</p>
<span class="badge">2014 → 2015 开发数据</span><span class="badge">九个预先选定特征</span><span class="badge">离线运行 · 无需联网</span><span class="badge">探索性结果</span>
<div class="stats"><div class="stat"><strong id="windows"></strong><span>本轮分析窗口</span></div><div class="stat"><strong id="records"></strong><span>捣固相关候选记录</span></div><div class="stat"><strong id="campaigns"></strong><span>关联记录合并后的施工阶段</span></div><div class="stat"><strong id="available"></strong><span>v2 至少一个方向具备最低覆盖的阶段</span></div></div>
<nav class="tabs"><button class="active" data-tab="events">事件变化</button><button data-tab="learning">少标签学习</button><button data-tab="iterations">迭代与覆盖</button><button data-tab="quality">数据与下一步</button></nav>
<section class="panel active" id="events">
<div class="card"><h2>前后变化是否来自共享的运行差异？</h2><p class="note">v0 逐记录展示原始变化；v1/v2 按施工阶段、数值方向、共同空间块与日期汇总。选择不同特征查看具体案例。</p>
<div class="controls"><label>分析版本<select id="version"></select></label><label>记录 / 施工阶段<select id="unit"></select></label><label>数字方向<select id="direction"></select></label><label>观测特征<select id="feature"></select></label></div>
<div id="coverage-note" class="callout"></div><div class="split"><div><h3>目标路段的每日观测</h3><div id="raw-plot" class="plot"></div></div><div><h3>同趟目标减参照</h3><div id="adjusted-plot" class="plot"></div></div></div>
<div id="effect-note" class="formula"></div><p class="note">每个点为日期级中位数。阴影标记施工阶段，过渡时段不进入前后比较。原始与调整图的目标样本可能因同趟参照覆盖而不同，效应以可配对样本为准。数值升降不自动等于状态改善或恶化。</p></div>
<div class="card"><h2>同一特征在各阶段的变化</h2><div id="effects-plot" class="plot"></div><p class="note">误差线仅在每侧至少四个日期时估计：当前阶段内的日期重采样区间；没有误差线表示覆盖不足以估计，不是零不确定性。两个方向属于同一施工阶段，不能算两个独立事件。</p></div>
</section>
<section class="panel" id="learning"><div class="card"><h2>少量标注日期，能学到多少？</h2><p class="note">预算单位是完整采集日期，不是独立故障事件。固定 2015 全部窗口作开发评价；三个分支使用相同日期预算和抽样。线与阴影为三个日期抽样方案的均值与范围。</p>
<div class="controls"><label>评价指标<select id="learning-metric"><option value="average_precision">平均精确率 AP</option><option value="roc_auc">ROC-AUC</option><option value="all_negative_mean_score">全负趟车平均模型评分（越低仅表示评分降低）</option></select></label></div><div id="learning-plot" class="plot tall"></div>
<div class="callout warning">这是已有任务上的少标签开发演示。日期之间仍可能共享维修事件、位置与运行条件；曲线不能支持少事件泛化或元学习优势。趟内相对分支使用完整趟车统计，属于离线整趟推断。</div>
<div id="learning-table" class="tablewrap"></div></div></section>
<section class="panel" id="iterations"><div class="card"><h2>三版各自解决什么问题</h2><div class="timeline"><div class="step"><h3>v0 / 可运行基线</h3><p>逐记录，分别比较维修前和后期。保留原始幅值，但相关记录可能重复描述同一施工过程。</p></div><div class="step"><h3>v1 / 调整分析单位</h3><p>按日期与空间关联合并施工阶段；共同空间块、同趟参照、日期汇总，减少重复记录与共享运行变化的影响。</p></div><div class="step"><h3>v2 / 根据数据质量迭代</h3><p>筛选同区域空间映射候选，排除其他已知作业同期重叠观测。报告保留下来的样本与覆盖缺口。</p></div></div></div>
<div class="card"><h2>所有阶段都保留在覆盖台账中</h2><div class="controls"><button id="download">下载当前版本覆盖表</button></div><div id="coverage-table" class="tablewrap"></div><p class="note">v2 重新分组后的编号仅在本版本内有效。观察期固定为前 60—7 天与完成后 7—60 天；每侧至少两个日期。目标与参照使用共同覆盖的 250 m 空间块。</p></div>
<div class="card"><h2>施工阶段合并规则的敏感性</h2><div id="sensitivity" class="tablewrap"></div><p class="note">合并采用空间重叠与日期间隔的传递关系；相同计数并不能证明分组正确，施工阶段仍需人工确认。</p></div></section>
<section class="panel" id="quality"><div class="card"><h2>读结果前需要知道的范围</h2><div id="audit" class="tablewrap"></div><div class="callout warning">现有标签表示维修记录关联。2015 年已经用于方法开发；本页不将其重新命名为独立确认数据。</div><ul><li>数值方向 1/2 尚未核实与 inbound/outbound 的映射，只作为分层变量。</li><li>本轮没有速度、载荷与环境协变量；同趟参照只能减去共享变化。</li><li>参照路段只是候选表中无已知同期映射作业，并非健康真值。</li><li>空间质量为候选映射标记；筛选后仍需实际核验。</li><li>耳蜗 ce 列经原提取代码核对为通道 RMS，不直接叫作能量。</li><li>非正或非有限值记为缺失，未使用虚构正值取对数。</li></ul></div>
<div class="card"><h2>接下来优先迭代</h2><ol><li>核实轨道方向、空间范围和相关作业组。</li><li>加入可靠速度与环境信息，匹配可比较日期。</li><li>补齐缺少前后覆盖的阶段与维修日志。</li><li>独立事件扩充后，开展留事件评价与简单分层模型。</li></ol><p><a href="RESULTS_CN.md">详细结果与方法说明</a> · <a href="results.json">完整聚合结果</a> · <a href="manifest.json">运行清单</a></p></div></section>
<footer>路线二研究 Demo · 2026-10-09 · 数据来自本地真实特征与候选维修表；分析结果写入独立目录。页面全部资源内嵌，双击即可使用。</footer>
</main><script>
const D=__DATA__;
const names={absolute:'绝对特征 · 逻辑回归',absolute_plus_relative:'绝对 + 趟内相对 · 逻辑回归',position_history:'位置历史参照'};
const versions={v0:'v0 · 逐记录原始前后差',v1:'v1 · 施工阶段 + 同趟参照',v2:'v2 · 空间质量筛选 + 同期作业排除'};
const $=id=>document.getElementById(id), fmt=(x,n=3)=>x==null?'—':Number(x).toFixed(n);
const escape=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const config={responsive:true,displaylogo:false};
const layout=(title,y)=>({paper_bgcolor:'#fff',plot_bgcolor:'#fff',font:{family:'Microsoft YaHei, sans-serif',size:12,color:'#18352f'},margin:{l:65,r:20,t:25,b:55},title:{text:title,font:{size:13}},xaxis:{title:'采集日期',gridcolor:'#edf1ea'},yaxis:{title:y,gridcolor:'#edf1ea'},legend:{orientation:'h',y:1.13},hovermode:'closest'});
function table(headers,rows){return '<table><thead><tr>'+headers.map(h=>'<th>'+escape(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(c=>'<td>'+escape(c)+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function options(id,rows){$(id).innerHTML=rows.map(([v,l])=>'<option value="'+escape(v)+'">'+escape(l)+'</option>').join('')}
function drawSeries(id,series,unit,y){const traces=['pre','post'].map((phase,i)=>{const data=series.filter(r=>r.phase===phase).sort((a,b)=>a.date.localeCompare(b.date));return {x:data.map(r=>r.date),y:data.map(r=>r.value),name:phase==='pre'?'维修前':'维修后',mode:'markers+lines',line:{color:i?'#a96726':'#1b6b58',width:1},marker:{size:7}}});const l=layout('',y);l.shapes=[{type:'rect',xref:'x',yref:'paper',x0:unit.start,x1:unit.end,y0:0,y1:1,fillcolor:'#e3e9e0',opacity:.65,line:{width:0},layer:'below'}];if(!series.length)l.annotations=[{text:'当前规则下没有可比较观测',showarrow:false,xref:'paper',yref:'paper',x:.5,y:.5}];Plotly.react(id,traces,l,config)}
function updateUnit(){const v=$('version').value;const old=$('unit').value;options('unit',D.campaigns[v].map(u=>[u.unit_id,u.unit_id+' · '+u.start+' · '+u.record_count+' 条记录']));if(D.campaigns[v].some(u=>u.unit_id===old))$('unit').value=old;updateDirection()}
function updateDirection(){const c=D.versions[$('version').value].coverage.filter(r=>r.unit_id===$('unit').value);options('direction',[...new Set(c.map(r=>r.direction))].map(v=>[v,'数字方向 '+v]));drawEvent()}
function drawEvent(){const version=$('version').value,unitId=$('unit').value,direction=$('direction').value,feature=$('feature').value;const unit=D.campaigns[version].find(u=>u.unit_id===unitId),V=D.versions[version];const c=V.coverage.find(r=>r.unit_id===unitId&&r.direction===direction);if(!unit||!c)return;const series=V.trajectories.filter(r=>r.unit_id===unitId&&r.direction===direction&&r.feature===feature);drawSeries('raw-plot',series.filter(r=>r.kind===(c.eligible?'target':'available_target')),unit,'自然对数特征');drawSeries('adjusted-plot',series.filter(r=>r.kind==='target_minus_reference'),unit,'目标 − 参照（对数差）');$('coverage-note').className='callout'+(c.eligible?'':' warning');$('coverage-note').textContent=unit.start+' — '+unit.end+'；目标 '+Math.round(unit.lo)+'—'+Math.round(unit.hi)+' m；原始可用前/后 '+c.available_pre_dates+' / '+c.available_post_dates+' 个日期，匹配后 '+c.pre_dates+' / '+c.post_dates+'；'+c.paired_passes+' 趟可配对运行。'+(c.eligible?' 满足最低覆盖。':' 当前不可形成前后效应：'+c.reason+'。');const effect=V.effects.find(r=>r.unit_id===unitId&&r.direction===direction&&r.feature===feature);$('effect-note').textContent=effect?((version==='v0'?'原始前后差':'参照调整后的前后差')+' = '+fmt(effect.effect_log)+'；exp(差) = '+fmt(effect.multiplicative_change)+'；'+(effect.ci_lower==null?'覆盖不足以估计日期区间。':'条件性日期区间 ['+fmt(effect.ci_lower)+', '+fmt(effect.ci_upper)+']。')):'当前覆盖不足，不输出效应。左图保留尚可观察的目标日期，供诊断覆盖缺口；这些观测尚未满足共同空间块条件。';drawEffects();drawCoverage()}
function drawEffects(){const v=$('version').value,f=$('feature').value;const data=D.versions[v].effects.filter(r=>r.feature===f);const l=layout('','前后变化（对数差）');l.xaxis={title:'分析单位 × 数字方向',tickangle:data.length>12?-60:0};l.shapes=[{type:'line',xref:'paper',yref:'y',x0:0,x1:1,y0:0,y1:0,line:{color:'#8a978d',dash:'dash'}}];if(!data.length)l.annotations=[{text:'没有满足最低覆盖的分析单位',showarrow:false,xref:'paper',yref:'paper',x:.5,y:.5}];const colors=data.map(r=>r.effect_log<0?'#447599':'#a96726');Plotly.react('effects-plot',[{x:data.map(r=>r.unit_id+' / '+r.direction),y:data.map(r=>r.effect_log),mode:'markers',marker:{size:10,color:colors},error_y:{type:'data',symmetric:false,array:data.map(r=>r.ci_upper==null?0:r.ci_upper-r.effect_log),arrayminus:data.map(r=>r.ci_lower==null?0:r.effect_log-r.ci_lower),visible:true,color:'#697a72'},customdata:data.map(r=>[r.pre_dates,r.post_dates,r.ci_scope]),hovertemplate:'%{x}<br>差值 %{y:.3f}<br>前/后日期 %{customdata[0]} / %{customdata[1]}<br>%{customdata[2]}<extra></extra>'}],l,config)}
function drawCoverage(){const data=D.versions[$('version').value].coverage;$('coverage-table').innerHTML=table(['阶段/记录','方向','起止日期','记录数','原始前/后日期','匹配前期日期','匹配后期日期','配对趟数','目标空间块','可分析','缺口'],data.map(r=>[r.unit_id,r.direction,r.start+' — '+r.end,r.record_count,r.available_pre_dates+' / '+r.available_post_dates,r.pre_dates,r.post_dates,r.paired_passes,r.target_bins,r.eligible?'是':'否',r.reason]));}
function drawLearning(){const metric=$('learning-metric').value,budgets=[...new Set(D.label_budget.map(r=>r.date_budget))].sort((a,b)=>a-b);const traces=[];const colors={absolute:'#447599',absolute_plus_relative:'#1b6b58',position_history:'#a96726'};const rows=[];Object.keys(names).forEach(branch=>{const summaries=budgets.map(k=>{const a=D.label_budget.filter(r=>r.branch===branch&&r.date_budget===k).map(r=>r[metric]);return {mean:a.reduce((s,v)=>s+v,0)/a.length,lo:Math.min(...a),hi:Math.max(...a)}});traces.push({x:budgets,y:summaries.map(x=>x.lo),mode:'lines',line:{width:0},showlegend:false,hoverinfo:'skip'},{x:budgets,y:summaries.map(x=>x.hi),mode:'lines',line:{width:0},fill:'tonexty',fillcolor:branch==='absolute'?'rgba(68,117,153,.10)':branch==='absolute_plus_relative'?'rgba(27,107,88,.10)':'rgba(169,103,38,.10)',showlegend:false,hoverinfo:'skip'},{x:budgets,y:summaries.map(x=>x.mean),name:names[branch],mode:'lines+markers',line:{color:colors[branch],width:2.5},marker:{size:7}});budgets.forEach((b,i)=>rows.push([b,names[branch],fmt(summaries[i].mean,4),fmt(summaries[i].lo,4)+' — '+fmt(summaries[i].hi,4)]));});const l=layout('',$('learning-metric').selectedOptions[0].textContent);l.xaxis={title:'标注采集日期数（不是独立事件数）',tickvals:budgets,gridcolor:'#edf1ea'};if(metric==='average_precision')l.shapes=[{type:'line',xref:'paper',yref:'y',x0:0,x1:1,y0:D.label_budget[0].test_prevalence,y1:D.label_budget[0].test_prevalence,line:{color:'#aab6ac',dash:'dot'}}];Plotly.react('learning-plot',traces,l,config);$('learning-table').innerHTML=table(['标注日期','分支','指标均值','抽样范围'],rows)}
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{document.querySelectorAll('[data-tab],.panel').forEach(e=>e.classList.remove('active'));b.classList.add('active');$(b.dataset.tab).classList.add('active');document.querySelectorAll('#'+b.dataset.tab+' .js-plotly-plot').forEach(p=>Plotly.Plots.resize(p))});
$('windows').textContent=D.audit.analysis_windows.toLocaleString();$('records').textContent=D.audit.tamping_candidate_records;$('campaigns').textContent=D.campaigns.v1.length;$('available').textContent=new Set(D.versions.v2.coverage.filter(r=>r.eligible).map(r=>r.unit_id)).size;
options('version',Object.entries(versions));$('version').value='v2';options('feature',Object.entries(D.features));$('feature').value='log_rms_z';$('version').onchange=updateUnit;$('unit').onchange=updateDirection;$('direction').onchange=drawEvent;$('feature').onchange=drawEvent;$('learning-metric').onchange=drawLearning;
$('sensitivity').innerHTML=table(['合并间隔','所有候选阶段数','空间质量筛选后阶段数'],D.grouping_sensitivity.map(r=>[r.gap_days+' 天',r.all_record_campaigns,r.reliable_record_campaigns]));
$('audit').innerHTML=table(['项目','数值 / 规则'],[['输入窗口',D.audit.input_windows.toLocaleString()],['分析窗口',D.audit.analysis_windows.toLocaleString()],['排除的 2013/2016 窗口',D.audit.excluded_windows_missing_log_years.toLocaleString()],['分析趟车',D.audit.analysis_passes],['采集日期',D.audit.analysis_dates],['2014 标注日期',D.audit.training_dates],['2015 开发日期',D.audit.development_dates],['对数变换非正/非有限数量',JSON.stringify(D.audit.invalid_feature_rows_before_year_filter)]]);
$('download').onclick=()=>{const rows=D.versions[$('version').value].coverage,headers=Object.keys(rows[0]);const csv='\ufeff'+[headers,...rows.map(r=>headers.map(h=>r[h]))].map(r=>r.map(v=>'"'+String(v).replace(/"/g,'""')+'"').join(',')).join('\n');const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));a.download=$('version').value+'_coverage.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
updateUnit();drawLearning();window.DEMO_READY=true;
</script></body></html>'''
    Path(path).write_text(template.replace('__PLOTLY__', get_plotlyjs()).replace('__DATA__', data), encoding='utf-8')
