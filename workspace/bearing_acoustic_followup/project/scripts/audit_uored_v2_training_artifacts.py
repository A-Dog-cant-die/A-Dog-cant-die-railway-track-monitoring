#!/usr/bin/env python3
"""Validate completed UORED v2 training folds from saved local artifacts.

No raw waveform or model inference is performed. Can be used while a run is in
progress, but only folds with a complete marker are accepted as complete.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

from run_uored_v2_preflight import sha256


def audit_run(run: Path, require_all: bool = True):
    protocol=json.loads((run/'protocol.json').read_text(encoding='utf-8'))
    seeds=protocol['seeds']; rates=protocol['learning_rates']; epochs=protocol['epochs']
    fold_reports=[]
    for fold in range(5):
        fdir=run/f'fold_{fold}'; marker=fdir/'complete.json'
        if not marker.exists():
            continue
        done=json.loads(marker.read_text(encoding='utf-8'))
        assert done['fold']==fold
        runs=done['runs']; assert len(runs)==len(rates)+len(seeds)-1
        actual={(r['seed'],r['lr']) for r in runs}
        assert len(actual)==len(runs)
        expected={(seeds[0],rate) for rate in rates}
        expected.update((seed,done['selected_learning_rate']) for seed in seeds[1:])
        assert actual==expected
        for info in runs:
            tag=f"seed_{info['seed']}_lr_{info['lr']}"
            history=json.loads((fdir/(tag+'.json')).read_text(encoding='utf-8'))
            ckpt=fdir/(tag+'.pt')
            assert history['seed']==info['seed'] and history['learning_rate']==info['lr']
            assert sha256(ckpt)==history['checkpoint_sha256']
            rows=history['epochs'];assert len(rows)==epochs
            assert [row['epoch'] for row in rows]==list(range(1,epochs+1))
            losses=np.array([r['loss'] for r in rows]); scores=np.array([r['validation_score'] for r in rows])
            assert np.isfinite(losses).all() and np.isfinite(scores).all()
            best=int(np.argmax(scores))
            assert history['best_epoch']==best+1==info['best_epoch']
            assert abs(history['best_validation_score']-scores[best])<1e-12
            assert abs(info['score']-scores[best])<1e-12
        first=[r for r in runs if r['seed']==seeds[0]]
        expected_rate=sorted(first,key=lambda x:(-x['score'],x['lr']))[0]['lr']
        assert expected_rate==done['selected_learning_rate']
        lr=json.loads((fdir/'lr_selection.json').read_text(encoding='utf-8'))
        candidates=lr['candidates']; assert {c['C'] for c in candidates}==set(protocol['C'])
        selected=sorted(candidates,key=lambda x:(-x['score'],x['C']))[0]
        assert selected['C']==lr['selected_C'] and abs(selected['score']-lr['validation_score'])<1e-12
        params=np.load(fdir/'lr_params.npz'); scale=np.load(fdir/'cnn_scaler.npz')
        assert params['coef'].shape==(5,128) and params['mean'].shape==(128,)
        assert params['classes'].tolist()==list(range(5))
        assert np.isfinite(params['coef']).all() and np.all(params['scale']>0)
        assert scale['mean'].shape==(1,64,1) and np.all(scale['scale']>0)
        receipt=done['noise_receipt']
        assert all(receipt[k] for k in ('category_sets_disjoint','source_ids_disjoint','audio_hashes_disjoint'))
        fold_reports.append({'fold':fold,'checked_fits':len(runs),'checked_epochs_per_fit':epochs,
                             'selected_learning_rate':done['selected_learning_rate'],
                             'selected_C':lr['selected_C']})
    if require_all:
        assert len(fold_reports)==5
        complete=json.loads((run/'TRAINING_COMPLETE.json').read_text(encoding='utf-8'))
        assert complete['complete_folds']==5 and not complete['outer_test_predictions_generated']
        assert complete['script_sha256']==protocol['script_sha256']
    return {'complete_folds_checked':len(fold_reports),'folds':fold_reports,
            'scope':'saved configuration, checkpoint hashes and model-selection arithmetic; no raw-data replay',
            'training_script_sha256_recorded':protocol['script_sha256']}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--allow-incomplete',action='store_true');args=p.parse_args()
    print(json.dumps(audit_run(args.run,require_all=not args.allow_incomplete),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
