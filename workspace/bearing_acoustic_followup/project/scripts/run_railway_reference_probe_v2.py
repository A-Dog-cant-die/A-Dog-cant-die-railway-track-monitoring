"""Correct V1's FFT-grid bug; reuse existing private-data checkpoints, no training."""
from __future__ import annotations
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy.fft import rfft
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import deep_stft_unseen_noise_repeats as pipe
from run_internal_blocked_representation_screen import indices_for_fold
from run_internal_catp_consistency_screen import smooth_response
OUT = ROOT / "results" / "railway_healthy_reference_filter_probe_v2_20261202"
SEEDS = (20261127, 20261128, 20261129)
NAMES = {
    "original": "原始信号，未施加滤波", "filtered": "合成滤波，不校准",
    "exact_inverse": "已知滤波器的精确波形恢复对照",
    "band_approximation": "正确频率映射的频带近似校准",
    "estimated": "8个健康窗估计校准",
    "paired_reference": "成对原始/滤波健康窗（额外信息对照）",
    "original_estimated": "原始信号仍按健康参考校准",
}

def raw_log(waves):
    win = np.hamming(512).astype(np.float32)
    result = []
    for start in range(0, len(waves), 64):
        b = np.asarray(waves[start:start+64], dtype=np.float32)
        b = b - b.mean(axis=1, keepdims=True)
        frames = np.lib.stride_tricks.sliding_window_view(b, 512, axis=1)[:, ::256, :]
        power = np.abs(rfft(frames * win, axis=-1, workers=1)) ** 2
        power = power[..., 1:].reshape(len(b), frames.shape[1], 64, 4).mean(axis=-1)
        result.append(np.log(power + 1e-8).transpose(0, 2, 1))
    return np.concatenate(result).astype(np.float32)

def normalize(raw, delta=None):
    z = raw if delta is None else raw - delta[None, :, None]
    return ((z-z.mean(axis=(1,2), keepdims=True))/(z.std(axis=(1,2),keepdims=True)+1e-6))[:,None].astype(np.float32)

def get_gain(seed, length):
    control = np.clip(np.random.default_rng(seed).normal(0,2,size=13),-6,6).astype(np.float32)
    control[0] = control[-1] = 0
    db = np.interp(np.linspace(0,1,length//2+1,dtype=np.float32),np.linspace(0,1,13,dtype=np.float32),control)[None,:]
    gain = np.power(10,db/20).astype(np.float32)
    gain /= np.sqrt(np.mean(gain*gain,axis=1,keepdims=True)+1e-12)
    return gain[0]

def metrics(y, pred):
    rec = recall_score(y,pred,labels=np.arange(8),average=None,zero_division=0)
    return {"n":len(y),"macro_f1":float(f1_score(y,pred,labels=np.arange(8),average="macro",zero_division=0)),
            "accuracy":float(accuracy_score(y,pred)),"balanced_accuracy":float(rec.mean()),
            "class_recall":rec.tolist(),"confusion_matrix":confusion_matrix(y,pred,labels=np.arange(8)).tolist()}

def checkpoint_path(seed, fold):
    dirname = "tfi_cd_stage1_blocked_screen_20261127" if seed==20261127 else f"tfi_cd_confirm_seed{seed}"
    return ROOT/"results"/dirname/f"timefold{fold:02d}"/f"noise_fold{fold:02d}"/f"seed{seed}"/"dynamic_log"/"best.pt"

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def main():
    started=time.perf_counter(); torch.set_num_threads(2)
    x=np.load(ROOT/"data/bearing_signals.npy",mmap_mode="r")
    y=np.load(ROOT/"data/bearing_labels.npy"); split=np.load(ROOT/"data/bearing_split.npy"); seg=np.load(ROOT/"data/bearing_segment.npy")
    rows=[]; checks=[]; receipts=[]; predictions=[]; hashes={}
    OUT.mkdir(parents=True,exist_ok=True)
    for fold in range(5):
        ti,vi,vs,gs=indices_for_fold(y,split,seg,fold)
        assert np.all(split[ti]==0) and np.all(split[vi]==0)
        healthy=vi[y[vi]==0]; ci=healthy[np.argsort(seg[healthy],kind="stable")][:8]
        vp={int(ix):i for i,ix in enumerate(vi)}; cp=np.array([vp[int(i)] for i in ci])
        queries={"legacy_536":np.setdiff1d(vi,ci),"guarded_464":vi[np.isin(seg[vi],vs[10:])]}
        assert len(queries["legacy_536"])==536 and len(queries["guarded_464"])==464
        assert min(seg[queries["guarded_464"]])>max(seg[ci])+2
        assert not np.intersect1d(ci,queries["guarded_464"]).size
        wave=np.asarray(x[vi],dtype=np.float32); raw=raw_log(wave)
        frontend_error=float(np.max(np.abs(normalize(raw)-pipe.spectral(wave,"stft"))))
        assert frontend_error<1e-6, frontend_error
        gain=get_gain(20261126+70000+fold,wave.shape[1]); changed=smooth_response(wave,20261126+70000+fold)
        reproduced=np.fft.irfft(np.fft.rfft(wave,axis=1)*gain,n=wave.shape[1],axis=1).astype(np.float32)
        assert np.max(np.abs(reproduced-changed))<1e-7
        restored=np.fft.irfft(np.fft.rfft(changed,axis=1)/gain,n=wave.shape[1],axis=1).astype(np.float32)
        error=float(np.linalg.norm(restored.astype(float)-wave)/np.linalg.norm(wave.astype(float)))
        assert error<1e-6,error
        raw_changed=raw_log(changed); raw_restored=raw_log(restored)
        source=raw_log(np.asarray(x[ti[y[ti]==0]],dtype=np.float32)).mean(axis=(0,2))
        natural=raw[cp].mean(axis=(0,2))-source
        estimated=raw_changed[cp].mean(axis=(0,2))-source
        paired=(raw_changed[cp]-raw[cp]).mean(axis=(0,2))
        # Match frequencies in Hz, rather than reusing integer FFT-bin indices.
        stft_gain=np.interp(np.fft.rfftfreq(512,1/25600),np.fft.rfftfreq(wave.shape[1],1/25600),gain)
        np.testing.assert_allclose(stft_gain,gain[np.arange(257)*25],rtol=0,atol=1e-12)
        band=np.log(np.mean(stft_gain[1:].reshape(64,4)**2,axis=1)).astype(np.float32)
        np.testing.assert_allclose(estimated,natural+paired,rtol=1e-4,atol=2e-5)
        crmse=lambda a,b:float(np.sqrt(np.mean(((a-a.mean())-(b-b.mean()))**2)))
        checks.append({"fold":fold,"frontend_max_abs_error":frontend_error,"inverse_relative_waveform_rmse":error,
                       "estimated_vs_band_raw_log_rmse":float(np.sqrt(np.mean((estimated-band)**2))),
                       "estimated_vs_band_centered_log_rmse":crmse(estimated,band),
                       "paired_vs_band_centered_log_rmse":crmse(paired,band),
                       "natural_reference_centered_log_rms":crmse(natural,np.zeros(64))})
        np.savez_compressed(OUT/f"offsets_fold{fold:02d}.npz",gain=gain,natural=natural,estimated=estimated,paired=paired,band=band)
        feats={"original":normalize(raw),"filtered":normalize(raw_changed),"exact_inverse":normalize(raw_restored),
               "band_approximation":normalize(raw_changed,band),"estimated":normalize(raw_changed,estimated),
               "paired_reference":normalize(raw_changed,paired),"original_estimated":normalize(raw,natural)}
        receipts.append({"fold":fold,"train_indices":ti.tolist(),"calibration_indices":ci.tolist(),
                         "queries":{k:v.tolist() for k,v in queries.items()},"reference_guard_segments":vs[8:10],"train_guard_segments":gs})
        for seed in SEEDS:
            path=checkpoint_path(seed,fold); hashes[str(path.relative_to(ROOT))]=sha(path)
            model=pipe.SmallCNN(); model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"]); model.eval()
            with torch.inference_mode():
                pred={k:np.concatenate([model(torch.from_numpy(v[i:i+256])).argmax(1).numpy() for i in range(0,len(v),256)]) for k,v in feats.items()}
            assert np.array_equal(pred["original"],pred["exact_inverse"])
            for partition,qi in queries.items():
                qp=np.array([vp[int(i)] for i in qi])
                for method,pr in pred.items():
                    rows.append({"fold":fold,"seed":seed,"partition":partition,"method":method,**metrics(y[qi],pr[qp])})
                    predictions.extend({"fold":fold,"seed":seed,"partition":partition,"method":method,"array_index":int(ix),"label":int(y[ix]),"prediction":int(pr[pos])} for ix,pos in zip(qi,qp))
            print(f"fold={fold} seed={seed} done; inverse relative RMS={error:.2e}",flush=True)
    summary={}
    for partition in queries:
        summary[partition]={}
        for method in feats:
            chosen=[r for r in rows if r["partition"]==partition and r["method"]==method]
            fm=[float(np.mean([r["macro_f1"] for r in chosen if r["fold"]==f])) for f in range(5)]
            summary[partition][method]={"macro_f1_mean":float(np.mean(fm)),"macro_f1_seed_averaged_fold_means":fm,
                "macro_f1_sd_across_seed_averaged_folds":float(np.std(fm,ddof=1)),
                "balanced_accuracy_mean":float(np.mean([r["balanced_accuracy"] for r in chosen])),
                "class_recall_mean":np.mean([r["class_recall"] for r in chosen],axis=0).tolist()}
    for name,items in (("fold_metrics.csv",rows),("predictions.csv",predictions)):
        with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    result={"version":2,"date":"2026-12-02","dataset":"private railway acoustic 25.6 kHz 8-class", "data_shape":list(x.shape),
        "eligible_rows":int(np.sum(split==0)),"evaluated_split_codes":[0],"seeds":list(SEEDS),
        "model":"existing dynamic-log SmallCNN, not the senior author's full model",
        "correction":"V1 mapped 2-512 Hz onto 50-12800 Hz. Its oracle, oracle RMSE and normalization explanation are withdrawn.",
        "limitations":["These development query labels previously participated in checkpoint epoch selection; scores are exploratory.",
            "No verified physical bearing/acquisition IDs. Equal segment IDs across classes are only time positions within each class.",
            "Three seeds and overlapping training folds are not independent bearing replicates.",
            "Only clean signals plus mild invertible synthetic filtering, not -15 dB conditions. Most clean folds are near ceiling.",
            "Exact inverse and paired-reference controls use extra knowledge and are not deployable methods or mathematical performance bounds."],
        "summary":summary,"implementation_checks":checks,"split_receipts":receipts,"checkpoint_sha256":hashes,
        "script_sha256":sha(Path(__file__)),"data_sha256":{n:sha(ROOT/"data"/n) for n in ("bearing_signals.npy","bearing_labels.npy","bearing_split.npy","bearing_segment.npy")},
        "runtime_seconds":time.perf_counter()-started}
    (OUT/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    lines=["# 私有铁路八分类：校准探针纠错复算 v2","","日期：2026-12-02。现有三个种子、五个时间块 SmallCNN，只推理，不训练。","",
        "## 旧结论纠正","","v1将12800点FFT的2–512 Hz增益用于512点STFT的50–12800 Hz。旧理想校准与相应RMSE无效，关于逐窗标准化消除频响的解释撤回。v2使用精确波形逆变换，单列正确映射的频带近似对照。","",
        "## 有时间间隔的查询结果","","每折前8个健康窗（4秒）作参考，其后2个时间窗作间隔；所有类别排除前10个时间序号，查询每折464窗、每类58窗。仅使用原训练分区内部。下表是五折×三个已有种子的分数均值，不是独立轴承上的确认分数。","",
        "| 条件 | Macro-F1 | Balanced accuracy |","|---|---:|---:|"]
    for k,v in summary["guarded_464"].items():lines.append(f"| {NAMES[k]} | {v['macro_f1_mean']:.4f} | {v['balanced_accuracy_mean']:.4f} |")
    lines += ["","## 检查与解释范围","",f"前端与原实现最大差：{max(c['frontend_max_abs_error'] for c in checks):.2e}；精确逆变换最大相对波形RMS误差：{max(c['inverse_relative_waveform_rmse'] for c in checks):.2e}。15个模型逆变换前后的预测逐窗完全一致。","",
        "原536查询窗的复算同时保留，帮助区分代码修正与划分变化。每行预测、索引、校准量和模型/数据哈希均已保存。","",
        "逐窗中心化只严格消除共同的对数增益偏置，不保证消除随频率变化的偏置。轻度滤波下分类分数变化小，不能单独归因于标准化。健康参考差包含原有时间变化，因此加入了未滤波时仍校准的对照。","",
        "本次校准估计只用已知健康窗；这些查询故障标签此前参与过模型挑选，所以仍属探索。五折与种子不是独立采集批次。本轮也不推断强噪声下的校准效果。","",
        "入口：`scripts/run_railway_reference_probe_v2.py`。"]
    (OUT/"纠错结果_CN.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps({"summary_guarded":summary["guarded_464"],"seconds":result["runtime_seconds"]},ensure_ascii=True),flush=True)

if __name__=="__main__":main()

