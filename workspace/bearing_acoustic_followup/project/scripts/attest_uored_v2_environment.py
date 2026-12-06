#!/usr/bin/env python3
"""Record or compare UORED v2 software and input hashes without saving paths.

For an already-running study the first receipt is retrospective: it cannot
establish what inputs contained before that receipt was taken.
"""
from __future__ import annotations
import argparse, hashlib, importlib.metadata, json, platform
from datetime import datetime, timezone
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def collect(noise):
    here=Path(__file__).resolve().parent
    scripts=('run_uored_v2_grouped_baselines.py','run_uored_v2_preflight.py',
             'run_uored_matched_noise_frontend.py','run_uored_grouped_logstft_baseline.py',
             'run_ahu_pam_public_grouped_baseline.py',
             'evaluate_uored_v2_grouped_baselines.py','audit_uored_v2_grouped_results.py',
             'audit_uored_v2_training_artifacts.py')
    packages=('numpy','scipy','pandas','scikit-learn','threadpoolctl','torch','torchvision','psutil')
    inputs=('noise_manifest.csv','noise_train.npy','noise_val.npy','noise_test.npy')
    return {'observed_at_utc':datetime.now(timezone.utc).isoformat(),
            'python_version':platform.python_version(), 'platform':platform.system(),
            'packages':{name:importlib.metadata.version(name) for name in packages},
            'script_sha256':{name:digest(here/name) for name in scripts},
            'noise_sha256':{name:digest(noise/name) for name in inputs},
            'interpretation':'Observation after training started; confirms snapshot at this time, not before.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--noise-data',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True);p.add_argument('--verify',action='store_true')
    args=p.parse_args();now=collect(args.noise_data)
    if args.verify:
        previous=json.loads(args.receipt.read_text(encoding='utf-8'))
        changed=[section for section in ('python_version','platform','packages','script_sha256','noise_sha256')
                 if now[section]!=previous[section]]
        print(json.dumps({'unchanged':not changed,'changed_sections':changed,
                          'original_observed_at_utc':previous['observed_at_utc'],
                          'verified_at_utc':now['observed_at_utc']},indent=2))
        if changed: raise SystemExit(1)
    else:
        if args.receipt.exists(): raise FileExistsError('Receipt exists; use --verify to compare')
        args.receipt.write_text(json.dumps(now,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(now,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
