"""No-fit/no-target-label inference of two frozen v12 candidates on cached stress inputs."""
from pathlib import Path
import argparse,hashlib,json,pickle,sys,datetime
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-root',required=True);ap.add_argument('--prior-root',required=True);a=ap.parse_args();run=Path(a.run_root).resolve();prior=Path(a.prior_root).resolve();g=run/'generalization';s=g/'regional_stress';out=g/'final_candidates';out.mkdir(exist_ok=False)
    sys.path.insert(0,str(run/'src'));from stability_core_r1 import predict,transform
    from ranking_core import predict as prior_predict,base_transform
    selected=read(run/'protocol/FINAL_REPRODUCTION_FREEZE.json')['selected_new_representatives'];assert selected==['A_P05_PARALLEL_b100_r1','A_P07_PARALLEL_b100_r1']
    index=pd.read_csv(s/'RECORD_INDEX.csv');conditions=read(s/'REGIONAL_STRESS_PROTOCOL_FREEZE.json')['conditions'];assert len(index)==12 and len(conditions)==12 and index.variant_id.is_unique
    previous_manifest=pd.read_csv(g/'OUTPUT_SHA256.csv')
    for row in previous_manifest.to_dict('records'):assert sha(g/row['path'])==row['sha256'],row['path']
    anchors=[run/'protocol/FINAL_REPRODUCTION_FREEZE.json',run/'src/stability_core_r1.py',run/'src/fast_pair_solver.py',run/'inputs/RAW.npy',run/'inputs/PCA_COMPONENT.npy',prior/'inputs/source_records_label_free.csv',prior/'models/CR136_051.pkl',s/'REGIONAL_STRESS_PROTOCOL_FREEZE.json',s/'RECORD_INDEX.csv',s/'FROZEN_MODEL_STRESS_SCORES.csv',g/'GENERALIZATION_RECEIPT.json']
    anchors.extend(s/'features'/f'{c}.npy' for c in conditions)
    specs={};models={}
    for tid in selected:
        r=read(run/'trials'/f'{tid}.json');mp=run/r['model_file'];assert sha(mp)==r['model_sha256'];anchors.extend([run/'trials'/f'{tid}.json',mp]);specs[tid]=r['spec']
        with mp.open('rb') as f:models[tid]=pickle.load(f)
        assert models[tid]['spec']==r['spec']
    before={str(p.relative_to(run)) if p.is_relative_to(run) else '../'+prior.name+'/'+str(p.relative_to(prior)):sha(p) for p in anchors}
    dump(out/'PROTOCOL_FREEZE.json',{'status':'frozen_before_cached_target_inference','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_final_selection_sha256':sha(run/'protocol/FINAL_REPRODUCTION_FREEZE.json'),'models':selected,'baseline':'v11 CR136_051 (existing scores reused and model inference rechecked)','records':12,'conditions':conditions,'feature_layout':'RAW136 then PCA_COMPONENT136; unchanged12x272 cached matrices','metrics':'No AP. Absolute condition-minus-original score changes / each model own training112 score standard deviation; within12 Spearman vs own original; compare normalized sensitivity with v11; direction/region descriptive','new_model_fit_calls':0,'target_labels_read':False,'raw_waveform_reopened':False,'scope':'These12 previously inspected unlabeled records are robustness diagnostics, not independent labeled confirmation. No target calibration. Lower sensitivity not higher task accuracy. Polarity inversion not travel-direction transfer.','input_sha256':before,'code_sha256':sha(__file__)})
    src=pd.read_csv(prior/'inputs/source_records_label_free.csv').set_index('variant_id');raw=np.load(run/'inputs/RAW.npy');comp=np.load(run/'inputs/PCA_COMPONENT.npy')
    with (prior/'models/CR136_051.pkl').open('rb') as f:old=pickle.load(f)
    all_models={'v11_CR136_051':old,**models};rows=[];traininfo=[]
    for tid,b in all_models.items():
        ids=b['spec']['training_ids'];assert len(ids)==112;ix=src.loc[ids].matrix_row_index.to_numpy(int);train=np.c_[raw[ix],comp[ix]].astype(float)
        fun=prior_predict if tid=='v11_CR136_051' else predict;trans=base_transform if tid=='v11_CR136_051' else transform
        st=fun(b,train);sd=float(st.std());assert sd>0 and np.isfinite(st).all();tr=trans(b,train)
        traininfo.append({'model':tid,'records':len(ids),'training_score_sd':sd,'transformed_dimensions':tr.shape[1],'training_max_abs_transformed':float(np.abs(tr).max())})
        for c in conditions:
            x=np.load(s/'features'/f'{c}.npy');scores=fun(b,x);z=trans(b,x);assert scores.shape==(12,) and np.isfinite(scores).all()
            for j,row in enumerate(index.to_dict('records')):rows.append({**row,'model':tid,'condition':c,'score':float(scores[j]),'score_div_training_SD':float(scores[j]/sd),'own_training_score_sd':sd,'max_abs_transformed':float(np.abs(z[j]).max())})
    df=pd.DataFrame(rows);assert len(df)==432 and not df.duplicated(['model','condition','variant_id']).any()
    originals=df[df.condition=='original'].set_index(['model','variant_id']).score
    df['original_score']=[originals.loc[(r.model,r.variant_id)] for r in df.itertuples()];df['score_change']=df.score-df.original_score;df['abs_score_change_train_sd']=df.score_change.abs()/df.own_training_score_sd
    df.to_csv(out/'ALL_MODEL_SCORES.csv',index=False);pd.DataFrame(traininfo).to_csv(out/'TRAINING_SCORE_REFERENCE.csv',index=False)
    back=pd.read_csv(out/'ALL_MODEL_SCORES.csv',float_precision='round_trip');assert np.array_equal(back.score,df.score)
    oldscores=pd.read_csv(s/'FROZEN_MODEL_STRESS_SCORES.csv',float_precision='round_trip').set_index(['variant_id','condition']).score
    base=back[back.model=='v11_CR136_051'];assert all(abs(r.score-oldscores.loc[(r.variant_id,r.condition)])<=1e-12 for r in base.itertuples())
    audit=[]
    for tid,b in all_models.items():
        fun=prior_predict if tid=='v11_CR136_051' else predict
        for c in conditions:
            q=back[(back.model==tid)&(back.condition==c)].set_index('variant_id').loc[index.variant_id];score=fun(b,np.load(s/'features'/f'{c}.npy'));delta=float(np.max(np.abs(score-q.score)))
            assert delta<=1e-12;audit.append({'model':tid,'condition':c,'records':len(q),'max_reload_delta':delta})
    pd.DataFrame(audit).to_csv(out/'PREDICTION_READBACK.csv',index=False)
    summary=[]
    for (model,c),q in back.groupby(['model','condition'],sort=False):
        summary.append({'model':model,'condition':c,'records':len(q),'median_abs_change_train_sd':q.abs_score_change_train_sd.median(),'max_abs_change_train_sd':q.abs_score_change_train_sd.max(),'spearman_vs_own_original':float(spearmanr(q.score,q.original_score).statistic),'max_abs_transformed':q.max_abs_transformed.max()})
    summary=pd.DataFrame(summary);summary.to_csv(out/'STRESS_SUMMARY.csv',index=False)
    bsummary=summary[summary.model=='v11_CR136_051'].set_index('condition');pair=[]
    for r in summary[summary.model!='v11_CR136_051'].to_dict('records'):
        oldr=bsummary.loc[r['condition']];pair.append({**r,'v11_max_abs_change_train_sd':oldr.max_abs_change_train_sd,'delta_max_abs_change_train_sd':r['max_abs_change_train_sd']-oldr.max_abs_change_train_sd,'v11_median_abs_change_train_sd':oldr.median_abs_change_train_sd,'delta_median_abs_change_train_sd':r['median_abs_change_train_sd']-oldr.median_abs_change_train_sd,'v11_spearman':oldr.spearman_vs_own_original,'delta_spearman':r['spearman_vs_own_original']-oldr.spearman_vs_own_original})
    pd.DataFrame(pair).to_csv(out/'PAIRED_SENSITIVITY_VS_V11.csv',index=False)
    back.groupby(['model','direction_code','condition'],sort=False).agg(records=('score','size'),median_abs_change_train_sd=('abs_score_change_train_sd','median'),max_abs_change_train_sd=('abs_score_change_train_sd','max')).reset_index().to_csv(out/'DIRECTION_STRESS.csv',index=False)
    back.groupby(['model','region','condition'],sort=False).agg(records=('score','size'),median_abs_change_train_sd=('abs_score_change_train_sd','median'),max_abs_change_train_sd=('abs_score_change_train_sd','max')).reset_index().to_csv(out/'REGION_STRESS.csv',index=False)
    for p in anchors:
        k=str(p.relative_to(run)) if p.is_relative_to(run) else '../'+prior.name+'/'+str(p.relative_to(prior));assert sha(p)==before[k],k
    for row in previous_manifest.to_dict('records'):assert sha(g/row['path'])==row['sha256'],row['path']
    receipt={'status':'complete_no_label_no_fit_diagnostic','added_candidate_models':selected,'new_model_fit_calls':0,'new_candidate_score_rows':288,'baseline_rechecked_score_rows':144,'all_saved_score_rows':432,'prediction_readback_passed':True,'raw_waveform_reads':0,'target_labels_read':False,'AP_computed':False,'training_records_per_model':112,'source_cache_and_model_hashes_unchanged':True,'previous_generalization_files_unchanged':True,'source_raw_sha_status':'The preceding branch actually rehashed all36waveforms unchanged; this cached-inference addition never reopened raw waveforms. No fresh all-library hash claim.','code_sha256':sha(__file__),'protocol_sha256':sha(out/'PROTOCOL_FREEZE.json'),'output_score_sha256':sha(out/'ALL_MODEL_SCORES.csv')};dump(out/'RECEIPT.json',receipt)
    # Write compact exact-number comparison for the parent report.
    table=[]
    for tid in all_models:
        z=summary[summary.model==tid];am=z[z.condition.str.contains('gain')];sign=z[z.condition.str.contains('polarity')]
        table.append({'model':tid,'global_gain_max_abs_change_train_sd':z[z.condition.str.startswith('all_gain')].max_abs_change_train_sd.max(),'single_channel_gain_max_abs_change_train_sd':z[z.condition.str.match('c[123]_gain')].max_abs_change_train_sd.max(),'gain_min_spearman':am.spearman_vs_own_original.min(),'polarity_max_abs_change':sign.max_abs_change_train_sd.max(),'max_abs_transformed':z[z.condition=='original'].max_abs_transformed.max()})
    pd.DataFrame(table).to_csv(out/'MODEL_COMPARISON.csv',index=False)
    text=['# v12 最终候选：相同跨区域缓存的无标签扰动对照','', '两项新增代表先由主任务冻结，本分支随后复用同一12条×12条件缓存做推断；没有用目标标签选择模型、尺度或阈值，没有重新读取波形，没有训练。432行包括288行新增候选评分及144行v11基线重算。所有模型各自以相同112条训练记录的评分标准差归一，避免直接比较任意缩放的排序分数。','', '|模型|全通道±10%最大变化/训练评分SD|单通道±10%最大变化/训练评分SD|增益后最小Spearman|原始目标最大变换值|','|---|---:|---:|---:|---:|']
    for r in table:text.append(f"|{r['model']}|{r['global_gain_max_abs_change_train_sd']:.8f}|{r['single_channel_gain_max_abs_change_train_sd']:.8f}|{r['gain_min_spearman']:.8f}|{r['max_abs_transformed']:.8f}|")
    text.extend(['','各条件全部结果见PAIRED_SENSITIVITY_VS_V11.csv；正的delta_max或delta_median表示相对基线评分敏感性增加，并不等同有真值性能下降。条件均保留，不挑有利扰动。clip8输出范围受设计约束；变换值小不能证明原始域差异消失。asinh的支持范围不能直接与线性z等义比较。','', '单通道极性翻转在这三项能量/功率型表示上的评分变化均为零。这个合成符号扰动不等于运行方向互换，更不覆盖通道交换、时间错位、传感器安装位置或速度变化。方向1/2各6条的描述保存在DIRECTION_STRESS.csv；没有方向专属真值，不能宣布方向泛化有效。','', '本轮反思：低预算成员的开发表现改善，并不会自动带来更强幅值不变性；应该同时看成员结果、完整预算下降和输入扰动代价。这些12条无标签便利记录只能反映有限稳健性，不能给出跨区域AP或健康结论。独立批次状态仍为confirmation_inputs_missing。','', '已逐模型/条件重新从磁盘载入矩阵并重算432分数（atol=1e-12），重核缓存、模型、源代码哈希不变。旧泛化文件逐项SHA不变，旧资料的确认缺件仍有效。'])
    (out/'REPORT_CN.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    pd.DataFrame([{'path':p.relative_to(out).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(out.rglob('*')) if p.is_file() and p.name!='OUTPUT_SHA256.csv']).to_csv(out/'OUTPUT_SHA256.csv',index=False)
    print(json.dumps(table),flush=True)
if __name__=='__main__':main()
