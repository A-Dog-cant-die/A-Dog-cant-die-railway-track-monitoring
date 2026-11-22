#!/usr/bin/env python
"""Batched CoNNear/IHC-ANF/CN-IC feature extraction for a selected row range.

Batching the shared IHC model removes the archived implementation's 201
separate predict calls. Default limit is deliberately small; set --limit to the
available sample count only when disk space and runtime have been assessed.
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import numpy as np
import pandas as pd



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--cn-clock-hz", type=int, default=51200)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="prepared run folder containing signals.npy and signal_manifest.csv")
    parser.add_argument("--connear-dir", type=Path, required=True,
                        help="directory containing the pinned CoNNear model JSON/H5 files")
    parser.add_argument("--verhulst-dir", type=Path, required=True,
                        help="directory containing ic_cn2018.py")
    parser.add_argument("--auditory-code-dir", type=Path, required=True,
                        help="directory containing the paper authors' my_ihc_anf_cn_ic.py and extra_functions.py")
    parser.add_argument("--resume", action="store_true",
                        help="resume an existing output shard using its .done.npy bitmap")
    args = parser.parse_args()
    if not (args.connear_dir / "cochlea.json").is_file():
        parser.error("--connear-dir must contain cochlea.json and the pinned weight files")
    if not (args.verhulst_dir / "ic_cn2018.py").is_file():
        parser.error("--verhulst-dir must contain ic_cn2018.py")
    if not (args.auditory_code_dir / "extra_functions.py").is_file():
        parser.error("--auditory-code-dir must contain extra_functions.py")

    import tensorflow as tf
    import tf_keras
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    sys.modules["keras"] = tf_keras
    sys.modules["keras.models"] = tf_keras.models
    sys.modules["keras.utils"] = tf_keras.utils
    sys.modules["keras.initializers"] = tf_keras.initializers
    legacy_model_from_json = tf_keras.models.model_from_json

    def compatible_model_from_json(payload, custom_objects=None, **kwargs):
        objects = {"Model": tf_keras.Model, **(custom_objects or {})}
        return legacy_model_from_json(payload, custom_objects=objects, **kwargs)

    tf_keras.models.model_from_json = compatible_model_from_json

    sys.path.insert(0, str(args.auditory_code_dir.resolve()))
    sys.path.insert(0, str(args.verhulst_dir.resolve()))
    from extra_functions import load_connear_model
    import ic_cn2018

    run_dir = args.run_dir.resolve()
    source_manifest = pd.read_csv(run_dir / "signal_manifest.csv")
    signals = np.load(run_dir / "signals.npy", mmap_mode="r")
    stop = min(args.start_row + args.limit, len(source_manifest))
    if args.start_row < 0 or args.start_row >= stop:
        raise ValueError("Invalid requested row range")
    rows = source_manifest.iloc[args.start_row:stop].reset_index(drop=True)
    out_path = args.output or (run_dir / f"auditory_features_rows{args.start_row}_{stop}.npy")
    done_path = out_path.with_suffix(".done.npy")
    shape = (len(rows), 192, 4550)
    if args.resume and out_path.exists():
        out = np.lib.format.open_memmap(out_path, mode="r+", dtype=np.float32, shape=shape)
        done = np.load(done_path) if done_path.exists() else np.zeros(len(rows), dtype=bool)
    else:
        out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=shape)
        done = np.zeros(len(rows), dtype=bool)

    model_dir = str(args.connear_dir.resolve())
    print("Loading pinned CoNNear weights", flush=True)
    cochlea = load_connear_model(model_dir, json_name="/cochlea.json", weights_name="/cochlea.h5", name="cochlea", crop=0)
    ihc = load_connear_model(model_dir, json_name="/ihc_1cf.json", weights_name="/ihc.h5", name="ihc")
    anfh = load_connear_model(model_dir, json_name="/anfh.json", weights_name="/anfh.h5", name="anfh")
    anfm = load_connear_model(model_dir, json_name="/anfm.json", weights_name="/anfm.h5", name="anfm")
    anfl = load_connear_model(model_dir, json_name="/anfl.json", weights_name="/anfl.h5", name="anfl")

    t0 = time.time()
    p0 = 2e-5
    for batch_start in range(0, len(rows), args.batch_size):
        batch_stop = min(batch_start + args.batch_size, len(rows))
        local_indices = np.arange(batch_start, batch_stop)
        local_indices = local_indices[~done[local_indices]]
        if local_indices.size == 0:
            continue
        source_indices = args.start_row + local_indices
        wave = np.asarray(signals[source_indices], dtype=np.float32)
        rms = np.sqrt(np.mean(wave.astype(np.float64) ** 2, axis=1, keepdims=True)).astype(np.float32)
        if np.any(rms <= 0):
            raise ValueError(f"Zero-energy bearing signal in source rows {source_indices.tolist()}")
        stim = (p0 * 10 ** (70.0 / 20.0) * wave / rms)[:, :, None]

        # Archived settings: no cochlea/IHC context, 16-sample cochlea and
        # 8-sample IHC alignment; CoNNear-IHC is weight-shared over CF.
        if stim.shape[1] % 16:
            pad = (-stim.shape[1]) % 16
            stim = np.pad(stim, ((0, 0), (0, pad), (0, 0)))
        stage_t0 = time.perf_counter()
        cochlea_out = cochlea.predict(stim, verbose=0)
        cochlea_seconds = time.perf_counter() - stage_t0
        if cochlea_out.shape[1] % 8:
            pad = (-cochlea_out.shape[1]) % 8
            cochlea_out = np.pad(cochlea_out, ((0, 0), (0, pad), (0, 0)))
        b, t, cf = cochlea_out.shape
        ihc_input = cochlea_out.transpose(0, 2, 1).reshape(b * cf, t, 1)
        ihc_flat = ihc.predict(ihc_input, verbose=0)
        ihc_out = ihc_flat.reshape(b, cf, ihc_flat.shape[1]).transpose(0, 2, 1)
        ihc_seconds = time.perf_counter() - stage_t0 - cochlea_seconds

        # Archived authors' context settings for the ANF input.
        anf_input = np.pad(ihc_out, ((0, 0), (7900, 256), (0, 0)))
        pad = (-anf_input.shape[1]) % 16384
        if pad:
            anf_input = np.pad(anf_input, ((0, 0), (0, pad), (0, 0)))
        ah = anfh.predict(anf_input, verbose=0) / 1e-2
        am = anfm.predict(anf_input, verbose=0) / 1e-2
        al = anfl.predict(anf_input, verbose=0) / 1e-2
        anf_seconds = time.perf_counter() - stage_t0 - cochlea_seconds - ihc_seconds

        cn_ic_t0 = time.perf_counter()
        for j, local_index in enumerate(local_indices):
            cn, _ = ic_cn2018.cochlearNuclei(ah[j], am[j], al[j], 13, 3, 3, args.cn_clock_hz)
            ic = ic_cn2018.inferiorColliculus(cn, args.cn_clock_hz)
            if ic.shape[0] < 4550 or ic.shape[1] != 201:
                raise ValueError(f"Unexpected IC shape {ic.shape}")
            selected = ic[:4550, 9:201].T.astype(np.float32)
            if selected.shape != (192, 4550):
                raise ValueError(f"CF crop mismatch: {selected.shape}")
            out[local_index] = selected
            done[local_index] = True
        cn_ic_seconds = time.perf_counter() - cn_ic_t0
        out.flush()
        np.save(done_path, done)
        print(f"Auditory batch rows {args.start_row + batch_start}:{args.start_row + batch_stop} done; elapsed={(time.time()-t0):.1f}s; stages={{'cochlea':{cochlea_seconds:.2f},'ihc':{ihc_seconds:.2f},'anf':{anf_seconds:.2f},'cn_ic':{cn_ic_seconds:.2f}}}", flush=True)

    meta = {
        "status": "batched_auditory_features_generated",
        "start_row": args.start_row,
        "stop_row_exclusive": stop,
        "n_samples": len(rows),
        "n_completed": int(done.sum()),
        "complete": bool(done.all()),
        "batch_size": args.batch_size,
        "sample_rate_hz": 51200,
        "spl_normalization_db": 70,
        "cn_ic_clock_hz": args.cn_clock_hz,
        "shape": list(out.shape),
        "dtype": "float32",
        "cf_slice": "cf[9:201]",
        "cf_low_hz": 113.2536626035544,
        "cf_high_hz": 10068.585001922725,
        "elapsed_seconds": time.time() - t0,
        "known_difference": "Batched weight-shared IHC is algebraically the same per-CF network call; no author auditory MAT reference is available for numerical parity.",
    }
    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
