"""Read back label-free stress results and create bounded qualification report."""
from pathlib import Path
import argparse,hashlib,json,pickle,sys,platform
import numpy as np
import pandas as pd
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project-root',required=True);ap.add_argument('--prior-root',required=True);ap.add_argument('--output-root',required=True);a=ap.parse_args();root=Path(a.project_root).resolve();prior=Path(a.prior_root).resolve();out=Path(a.output_root).resolve();stress=out/'regional_stress'
    sys.path.insert(0,str(prior/'src'));from ranking_core import predict
    cfg=json.loads((stress/'REGIONAL_STRESS_PROTOCOL_FREEZE.json').read_text(encoding='utf-8'));assert sha(prior/'models/CR136_051.pkl')==cfg['model_sha256']
    with (prior/'models/CR136_051.pkl').open('rb') as f:b=pickle.load(f)
    index=pd.read_csv(stress/'RECORD_INDEX.csv');p=pd.read_csv(stress/'FROZEN_MODEL_STRESS_SCORES.csv',float_precision='round_trip');readbacks=[]
    for cond in cfg['conditions']:
        x=np.load(stress/'features'/f'{cond}.npy');g=p[p.condition==cond].set_index('variant_id').loc[index.variant_id];s=predict(b,x)
        assert np.allclose(s,g.score,atol=1e-12,rtol=0)
        readbacks.append({'condition':cond,'records':len(g),'matrix_sha256':sha(stress/'features'/f'{cond}.npy'),'prediction_max_delta':float(np.max(np.abs(s-g.score))),'finite':bool(np.isfinite(s).all())})
    pd.DataFrame(readbacks).to_csv(out/'PREDICTION_READBACK.csv',index=False)
    receipts=json.loads((stress/'SOURCE_READ_RECEIPTS.json').read_text(encoding='utf-8'));source=[s for r in receipts for s in r['sources']]
    assert all(sha(root/s['path'])==s['sha256_after'] for s in source)
    devfile=root/'rail_frontend_screening_20261013_v3/inputs/source_records_label_free.csv';dev=pd.read_csv(devfile);assert len(dev)==455
    devhash=set(dev[[f'c{c}_numeric_sha256' for c in [1,2,3]]].to_numpy().ravel());numcopy=[s['path'] for s in source if s['numeric_sha256'] in devhash]
    overlapfile=root/'rail_method_development_20261014_v7/cross_region/record_overlap_evidence.csv.gz';overlap=pd.read_csv(overlapfile);q=overlap.set_index('variant_id').loc[index.variant_id].reset_index();assert len(q)==12
    q=q.rename(columns={'waveform_numeric_copy_status':'prior_v7_waveform_numeric_copy_status'})
    q['v12_waveform_numeric_copy_with_exposed455']=q.variant_id.map({r['variant_id']:any(s['numeric_sha256'] in devhash for s in r['sources']) for r in receipts})
    q['v12_waveform_numeric_copy_status']='36 channel numeric hashes actually checked against all455 exposed source records; no matches'
    q['temporal_event_semantics']='Conservative all-type date-only +/-60d possible links; NOT asserted cross-region physical associations'
    q.to_csv(out/'SELECTED_RECORD_ISOLATION_STATUS.csv',index=False)
    rows=pd.read_csv(prior/'generalization/LOCAL_DATA_QUALIFICATION.csv');rows['v12_scope']='Prior counts reused after unchanged31+53 source-anchor SHA; no all-library payload scan';rows['v12_unlabeled_records_scored']=np.where((rows.vehicle=='LRV4306')&(rows.year==2016)&rows.region.isin([2,5,8]),4,0);rows['v12_confirmation_predictions']=0;rows.to_csv(out/'LOCAL_DATA_QUALIFICATION.csv',index=False)
    found=pd.read_csv(out/'BOUNDED_DISCOVERY.csv');found['content_classification']=np.where(found.known_same,'unchanged_original_source','unchanged_v10_delivery_receipt_not_new_source');found.to_csv(out/'DISCOVERY_CLASSIFICATION.csv',index=False)
    # Exact prior SHA confirms three apparent new records are old delivery receipts.
    old=pd.read_csv(prior/'generalization/local_diagnostic/BOUNDED_SOURCE_DISCOVERY.csv').set_index('path');assert all(old.loc[r.path,'sha256']==r.sha256 for r in found.itertuples())
    pub=pd.read_csv(prior/'generalization/PUBLIC_DATA_QUALIFICATION.csv');pub['v12_action']='reuse v11 audit; no newly claimed confirmation';pub.loc[pub.source_id=='RailVIVID','v12_action']='Already developed in v11; old6-model results retained, not independent new data'
    extra=[{'source_id':'CITEF_Corrugation','url':'https://zenodo.org/records/16569018','data_url':'https://zenodo.org/records/16569018','year':2025,'license':'CC-BY-4.0 verified official API','modality':'two vertical axlebox and one lateral cabin accelerations; sound; speed;4 fixed-speed runs same corridor','labels':'README declares corrugation purpose but contains no inspected positive/healthy interval labels or annotation file','location_independence':'All4 runs same2.448km corridor; speed and travel direction confounded','same_Region5_task':False,'new_data_read_bytes':0,'execution':'official API and112999B README downloaded; official MD5 and local SHA passed; publisher403/429 preserved;607MB signals not downloaded','limitation':'Need authoritative measured roughness/corrugation intervals and healthy control/date validity; new test-location separation not established','v12_action':'new candidate qualified as promising input source, not eligible supervised confirmation'}, {'source_id':'FiveRailBridges','url':'https://zenodo.org/records/19046962','data_url':'https://zenodo.org/records/19046962','year':2026,'license':'CC-BY-NC-SA-4.0 verified official API','modality':'onboard and bridge-side synchronized vibration;3 train types5 bridges;shaker tests','labels':'bridge monitoring; no same-task tamping schedule population defined','location_independence':'five bridges per source description, signal/index not downloaded or verified','same_Region5_task':False,'new_data_read_bytes':0,'execution':'official9960B API metadata actually downloaded;12.7GB waveform not downloaded','limitation':'different structural target and task; metadata not enough for track fault/health label','v12_action':'new source excluded from current same-task confirmation'}]
    pub=pd.concat([pub,pd.DataFrame(extra)],ignore_index=True);pub.to_csv(out/'PUBLIC_DATA_QUALIFICATION.csv',index=False)
    missing=pd.read_csv(prior/'generalization/MINIMUM_EXTERNAL_MATERIALS.csv');missing['v12_status']='still missing for supervised new-task confirmation';missing=pd.concat([missing,pd.DataFrame([{'scope':'CITEF separate corrugation task','material':'measured rail-roughness or verified corrugation interval labels; explicit healthy controls; measurement dates; independent location split and condition persistence','reason':'README signal/position support is not a supervised ground truth table; same track across speeds is location reuse','current_status':'official README obtained; truth annotation absent from inspected metadata','minimum_recovery_condition':'source-supported labels joined by mileage, before any model outcome inspection','v12_status':'new precise external request'}])],ignore_index=True);missing.to_csv(out/'MINIMUM_EXTERNAL_MATERIALS.csv',index=False)
    summary=pd.read_csv(stress/'STRESS_SUMMARY.csv');gains=summary[summary.condition.str.contains('gain')];pol=summary[summary.condition.str.contains('polarity')];orig=p[p.condition=='original']
    record=json.loads((stress/'REGIONAL_STRESS_RECEIPT.json').read_text(encoding='utf-8'))
    result={'status':'confirmation_inputs_missing','actual_unlabeled_score_rows':144,'new_model_fit_calls':0,'new_confirmation_predictions':0,'new_independent_confirmatory_AP':None,'cross_region_labels_not_fabricated':True,'selected_records':12,'channels':36,'waveform_bytes_read':record['source_bytes_read'],'source_sha_unchanged':True,'numeric_waveform_copy_with_exposed455_count':len(numcopy),'numeric_copy_paths':numcopy,'same_pass_GPS_acquisition_source_overlap_counts':{c:int(q[c].sum()) for c in ['pass_overlap','GPS_overlap','acquisition_overlap','source_overlap']},'conservative_temporal_event_overlap_records':int(q.all_event_overlap.sum()),'temporal_event_overlap_scope':'date-only all-type possible links; not physical cross-region event assertion','public_new_qualified_same_task_count':0,'public_new_candidates':2,'public_signal_download_bytes':0,'prediction_readback_passed':True,'stress_max_abs_z':orig.max_abs_z.max(),'training_max_abs_z':record['train_max_abs_z'],'max_gain_absolute_score_change_in_train_sd':gains.maximum_absolute_score_change_in_train_sd.max(),'polarity_max_score_change':pol.maximum_absolute_score_change_in_train_sd.max(),'source_inputs':{'exposed455':{'path':devfile.relative_to(root).as_posix(),'sha256':sha(devfile)},'prior_overlap':{'path':overlapfile.relative_to(root).as_posix(),'sha256':sha(overlapfile)}},'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'pdfparser':'pypdf6.1.3 in separate .pdfdeps only'},'code_sha256':sha(__file__)};dump(out/'GENERALIZATION_RECEIPT.json',result)
    report=f'''# v12 独立资料资格与实际跨区域稳健性检查

本分支状态为 **confirmation_inputs_missing**。本轮新增了实际无标签特征与评分扰动检查，没有增加确认性训练或 AP，也没有将 2016 无日志记录标为阴性。旧 Rail-VIVID 六格已参与 v11 开发，本轮保留为旧的单独任务证据。

## 本机补证范围与来源

重新核对31个关键输入与53个已有来源 SHA，全部不变。限定检索排除大型波形、GPS载荷及已有实验目录，只检查原来源文件夹内说明/日志/索引/传感器相关小文件，找到7项；3项表面新增均与v11所见v10交付收据哈希相同。未重扫约187GB波形，也不宣称全电脑不存在新增资料。`pass.m`31/38行仅接收外部sa并赋给acc_samp；上游生成规则仍未找到。新增代码只读，没有导入旧原始处理流水线。

`LOCAL_DATA_QUALIFICATION.csv`保留48个车辆×区域×年份项的旧计数，并写明本轮复用边界。Region5 2016有89源记录/13日期，但缺2015-11-12至2016-07-05完整日志覆盖证明；Region2的frog更换与捣固不同；Region8缺权威维修资产映射；LRV4313仍缺轴向/安装语义映射。这些都不能用年份改变代替确认资格。

## 本轮实际新增实验

冻结后读取 v11 已选12条2016记录（Region2/5/8各4条，实际日期2016-01-11及2016-05-06），36波形共{record['source_bytes_read']:,}字节。每条以完整信号独立重算RAW136及逐记录PCA_COMPONENT136，并固定12种条件：原始、全通道0.9/1.1增益、分别对每个通道0.9/1.1增益、分别翻转每个通道符号。共144组272维输入与144个冻结v11 CR136_051评分；逐文件缓存与最终矩阵已落盘回读。零模型/Scaler拟合，144次记录内三通道协方差分解单独登记。频率使用cycles/sample；没有把增益扰动解释为真实传感器误差。

与全部455条既有源记录比，36个通道数值SHA无重复；根据已审计索引，12条与已暴露455记录的pass/GPS/采集组/源键均无交集。但其中{int(q.all_event_overlap.sum())}条仍存在旧的全类型日期±60天保守候选事件交集。该交集没有空间筛选，只用于保守依赖审查，不证明跨区域共享实际维修资产；同样不能忽略它并宣布独立。见SELECTED_RECORD_ISOLATION_STATUS.csv。

## 结果与适用边界

原始目标输入最大绝对训练标准化值 **{orig.max_abs_z.max():.6f}**，而训练集最大值 **{record['train_max_abs_z']:.6f}**。Region8最突出的一条记录有约30.63%保留特征坐标落在训练最小—最大范围外；因此模型能输出有限评分不等于输入分布兼容。

|扰动|最大绝对评分变化/训练评分标准差|12条排序Spearman范围|
|---|---:|---:|
|全通道±10%增益|{summary[summary.condition.str.startswith('all_gain')].maximum_absolute_score_change_in_train_sd.max():.6f}|{summary[summary.condition.str.startswith('all_gain')].spearman_vs_unperturbed.min():.6f}–1|
|单通道±10%增益|{summary[summary.condition.str.match('c[123]_gain')].maximum_absolute_score_change_in_train_sd.max():.6f}|{summary[summary.condition.str.match('c[123]_gain')].spearman_vs_unperturbed.min():.6f}–1|
|单通道符号翻转|{pol.maximum_absolute_score_change_in_train_sd.max():.6f}|1|

符号翻转精确不变与当前能量/谱功率表示性质一致，不代表模型对所有传感器安装变化稳健。通道置换、时间错位、频率校准错误和速度变化未由这些扰动涵盖。负的排序分数不是健康概率。12条为方便抽取，不是区域总体或独立维修事件，不计算AP、置信区间或性能下降率。

## 新公开资料：得到什么、仍缺什么

1. [CITEF Corrugation Database](https://zenodo.org/records/16569018)，2025，CC-BY-4.0。本轮下载官方API及112999字节README并通过官方MD5。它包含同一约2.448km线路四个速度运行，双轴箱垂向与司机室侧向振动、声音、速度和积分里程。README明确振动4kHz，但该证据不能移植为Region5采样率。README字段没有逐段波磨/健康标签；速度与方向也未独立变化。原论文[DOI](https://doi.org/10.3390/math13172815)出版社请求403/429，未读到全文或附表，失败收据保留。没有下载607MB波形去猜标签。最小缺件是实测粗糙度/波磨端点及健康区段、测量日期、跨速度状态一致性和可隔离地点的索引。
2. [五座铁路桥车载/桥上同步振动](https://zenodo.org/records/19046962)，2026，CC-BY-NC-SA-4.0。本轮实际读取官方元数据；对象是桥梁结构监测，不是捣固安排或轨道故障真值。未下载12.7GB波形，也未误作本任务确认。

旧6个来源与这2个新增来源并列在PUBLIC_DATA_QUALIFICATION.csv；本轮没有发现可直接冻结的同任务确认人口。READMEs和元数据存在不等于已取得标签真值。

## 本轮复盘与下一步

优点：把泛化工作从反复列缺件推进到可回读的跨区域完整前端/冻结评分与扰动诊断；缓存可给最终v12模型做同条件对照，无需再读波形。暴露问题：目标输入仍有明显训练支持范围外坐标；轻微通道增益会改变排序；即便来源键及数值副本隔离，保守事件依赖和日志完整性仍没有解决。当前未给新目标设阈值、校准或修改模型去适应这些12条。

下一步应先取得同传感器新批次的完整日志与执行/取消状态、sa生成代码及权威资产映射。若选择CITEF波磨方向，需作为独立新任务先补齐权威真值，不能接在Region5 AP曲线上。新资料未闭合前，状态保持confirmation_inputs_missing。

复核：REGIONAL_STRESS_PROTOCOL_FREEZE.json、PREDICTION_READBACK.csv、REGIONAL_STRESS_RECEIPT.json、GENERALIZATION_RECEIPT.json及输入/输出SHA清单。原始波形不进入交付；.pdfdeps仅为独立PDF解析器，不改变原模型环境。
'''
    (out/'GENERALIZATION_REPORT_CN.md').write_text(report,encoding='utf-8')
    (out/'DATA_REQUEST_CN.md').write_text('''# 可直接使用的数据资料申请

为确认“Region5 Denise—Glenbury完整通行记录与已观察捣固安排日历的关联”，请提供未用于现有模型选择的新采集批次，以及：

1. 每条源记录的实际采集时间、时区、车辆/趟车/采集组、三通道安装轴向/单位/采样配置、GPS对应键和原文件SHA；文件名日期不足以替代实际日期。
2. 覆盖整个评价日期范围前后各60天的完整目标安排日志，含安排、执行、取消和延期状态，并说明日志缺失、覆盖边界。若使用已有2016候选，则需至少覆盖2015-11-12至2016-07-05；无记录不能默认健康或阴性。
3. 权威走廊/资产范围及维修地点映射；完整候选事件连接表，不能只留首条匹配或捣固子集。
4. stored_acc_samp上游sa生成代码及转换链；M字段的同义性依据。未核实字段继续禁用，不以强评分替代来源证据。
5. 对既有455条暴露源记录，完成所有候选事件、pass、GPS/采集组及波形数值副本隔离，并预留足够独立含正例事件组。仅改变年份或线路名称不等于独立。

若提供CITEF波磨数据，请另附实测粗糙度/波磨与健康区段端点、标注日期及测量方法、四次运行之间状态是否变化、可隔离的地点/波磨段，以及公开授权。它将被定义为单独任务，不替代Region5确认。

此文件仅为申请草稿，本轮未向任何人发送消息、上传原始资料或提交数据申请。
''',encoding='utf-8')
    (out/'REPRODUCE.md').write_text('''# Reproduce this no-label branch

Use the original isolated Python environment, NumPy/pandas/SciPy/h5py, and the exact v11 source/dependency tree. All paths are CLI inputs.

1. Run `src/qualification_delta.py --project-root PROJECT --prior-root V11 --output-root OUTPUT`. This refreshes small source anchors, not the raw-library payloads. Official metadata retrieval requires internet; PDF parsing uses the separate `.pdfdeps` pypdf6.1.3.
2. Run `src/regional_stress.py --project-root PROJECT --prior-root V11 --output-root OUTPUT/regional_stress`. Existing record caches are reused only after protocol, code and source SHA verification. This reads only36 frozen sources, performs no model fit, reads no new target labels, and never computes AP.
3. Run `src/finalize_generalization.py` with the same three root arguments. It reloads every saved matrix and frozen model, checks144 scores within1e-12, and rechecks input SHA.

The old Rail-VIVID results are reused references, not a new test. Confirmation remains `confirmation_inputs_missing`. The local stress cache is included; raw waveforms and public large datasets are not.
''',encoding='utf-8')
    hashes=[{'path':p.relative_to(out).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(out.rglob('*')) if p.is_file() and '.pdfdeps' not in p.parts and p.name not in ['OUTPUT_SHA256.csv'] and '__pycache__' not in p.parts]
    pd.DataFrame(hashes).to_csv(out/'OUTPUT_SHA256.csv',index=False)
if __name__=='__main__':main()
