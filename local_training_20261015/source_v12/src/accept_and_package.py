"""Read-only acceptance of experiments, then create a new checked delivery.

Never trains or imports archived model objects. Refuses existing release files.
"""
import argparse
import io
import zipfile
from collections import Counter
from common import Path, pd, np, sha, read, dump, now, metric

AUDITS = [
    'BASELINE_ACCEPTANCE.json',
    'R1_TRIALS_INDEPENDENT_AUDIT.json',
    'R2_TRIALS_INDEPENDENT_AUDIT.json',
    'FINAL_REPRODUCTION_AUDIT.json',
    'FINAL_REPRODUCTION_TRIALS_INDEPENDENT_AUDIT.json',
    'FINAL_FIT_ACCOUNTING_v2.json',
    'FINAL_INPUT_IMMUTABILITY.json',
    'FINAL_TABLES_INDEPENDENT_AUDIT.json',
    'GENERALIZATION_INDEPENDENT_AUDIT.json',
    'portable_reproduction/PORTABLE_REPRODUCTION_INDEPENDENT.json',
]

def check_prediction(d, r, ev):
    assert d.variant_id.is_unique
    for col in ['variant_id', 'label', 'calendar_date', 'direction']:
        assert d[col].tolist() == ev[col].tolist(), (r['trial_id'], col)
    assert len(d) == 251 and d.label.sum() == 160
    assert np.isfinite(d.score).all()
    m = metric(d, d.score)
    for key, value in r['metrics'].items():
        assert np.isclose(m[key], value, rtol=0, atol=1e-12), (r['trial_id'], key)
    return m

def excluded(p, root):
    rel = p.relative_to(root)
    return (p.name == 'LOCAL_PATHS.private.json' or p.name == 'DELIVERY_MANIFEST_SHA256.json'
            or '__pycache__' in rel.parts or '.pdfdeps' in rel.parts
            or p.suffix in {'.pyc', '.tmp'})

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--output-zip', type=Path, required=True)
    a = p.parse_args(); root = a.run_root.resolve(); out = a.output_zip.resolve()
    receipt_path = out.with_suffix('.RECEIPT.json')
    sha_path = out.with_suffix('.SHA256.txt')
    assert root not in out.parents, 'Release must be outside the run directory'
    for f in [out, receipt_path, sha_path, root/'FINAL_ACCEPTANCE.json', root/'DELIVERY_MANIFEST_SHA256.json']:
        assert not f.exists(), str(f)
    for rel, entry in read(root/'INPUT_SHA256.json').items():
        assert sha(root/rel) == entry['sha256'], rel
    audits = {}
    for rel in AUDITS:
        f = root/'audit'/rel; obj = read(f)
        assert str(obj.get('status', '')).startswith('passed'), (rel, obj.get('status'))
        audits[rel] = sha(f)
    plans = [read(root/'protocol'/name) for name in
             ['ROUND1_STABILITY_FREEZE.json','ROUND2_STABILITY_FREEZE.json']]
    ids = [s['trial_id'] for plan in plans for s in plan['trials']]
    assert len(ids) == len(set(ids)) == 324
    cohort = pd.read_csv(root/'inputs/split_manifest.csv', float_precision='round_trip')
    ev = cohort[cohort.side.eq('evaluation')].sort_values('variant_id')
    assert len(ev) == 251 and ev.label.sum() == 160
    trials = [read(f) for f in sorted((root/'trials').glob('*.json'))]
    assert len(trials) == 329
    status = Counter(r['status'] for r in trials)
    assert status == {'success':303, 'reused':26}, status
    actual = {r['trial_id']:r for r in trials}
    for plan in plans:
        for spec in plan['trials']:
            assert actual[spec['trial_id']]['spec'] == spec
    results = {}
    for r in trials:
        assert r['numerically_eligible']
        for pathkey, hashkey in [('prediction_file','prediction_sha256'), ('model_file','model_sha256')]:
            assert sha(root/r[pathkey]) == r[hashkey], r['trial_id']
        if 'plan_file' in r:
            assert sha(root/r['plan_file']) == r['plan_sha256']
        d = pd.read_csv(root/r['prediction_file'], float_precision='round_trip')
        results[r['trial_id']] = check_prediction(d, r, ev)
    ledger = [line for line in (root/'fit_ledger.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    assert len(ledger) == 1704
    fits = read(root/'audit/FINAL_FIT_ACCOUNTING_v2.json')
    assert fits['total_actual_fit_calls_across_scopes'] == 1708
    assert fits['portable_reproduction_fit_calls'] == 4
    assert sum(r['fit_calls'] for r in trials) == 1704
    baseline = results['A_P00_PARALLEL_b100_r1']['pooled_AP']
    assert abs(baseline - .9588539637327398) < 1e-12
    best_formal = max(results[t]['pooled_AP'] for t in ids if t.endswith('b100_r1'))
    assert best_formal <= baseline + 1e-12
    main_report = root/'reports/FINAL_REPORT_CN.md'
    assert main_report.exists()
    acceptance = {
        'status':'passed_developmental_run_acceptance', 'utc':now(),
        'task':'Region5 complete-pass association with observed tamping schedule within +/-60 days; not physical-defect truth',
        'evaluation_records':251, 'positive_records':160, 'evaluation_dates':56,
        'same_records_labels_and_primary_metric':True,
        'development_only':True, 'formal_registered_cells':324,
        'formal_registered_cells_complete':324, 'main_trial_receipts':329,
        'main_status_counts':dict(status), 'main_fit_calls':1704,
        'portable_reproduction_fit_calls':4, 'total_actual_fit_calls':1708,
        'initial_unexecuted_conceptual_cells':'superseded before formal search by ROUND1_STABILITY_FREEZE; not incomplete experiments',
        'retained_full_budget_best_AP':baseline,
        'further_full_budget_AP_improvement':False,
        'low_budget_instability_fully_resolved':False,
        'new_representative_AP':{t:results[t]['pooled_AP'] for t in
            ['A_P05_PARALLEL_b100_r1','A_P07_PARALLEL_b100_r1']},
        'independent_confirmation':'confirmation_inputs_missing',
        'independent_confirmation_fits':0, 'independent_confirmation_predictions':0,
        'unlabeled_regional_diagnostic_scores':432,
        'all_main_trial_prediction_readbacks':329, 'metric_absolute_tolerance':1e-12,
        'audit_sha256':audits, 'final_report_sha256':sha(main_report),
        'input_manifest_sha256':sha(root/'INPUT_SHA256.json'),
        'packaging_code_sha256':sha(Path(__file__)),
        'no_new_model_training_in_acceptance_or_packaging':True,
        'limitations':['2015 repeatedly used for development selection','9 draws are not independent confirmations',
                       'single positive conservative evaluation dependency component',
                       'some branches use additional unlabeled training features and are reported separately'],
    }
    dump(root/'FINAL_ACCEPTANCE.json', acceptance)
    files = sorted(f for f in root.rglob('*') if f.is_file() and not excluded(f, root))
    manifest = {f.relative_to(root).as_posix():{'sha256':sha(f),'bytes':f.stat().st_size} for f in files}
    dump(root/'DELIVERY_MANIFEST_SHA256.json', {'utc':now(),'files':manifest,
         'excluded':['LOCAL_PATHS.private.json','generalization/.pdfdeps/**','**/__pycache__/**','*.pyc','*.tmp'],
         'manifest_self_hash':'Covered by outer ZIP SHA and receipt; not recursively self-listed'})
    files.append(root/'DELIVERY_MANIFEST_SHA256.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'x', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            z.write(f, f.relative_to(root).as_posix())
    import hashlib
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == set(manifest) | {'DELIVERY_MANIFEST_SHA256.json'}
        for rel, entry in manifest.items():
            data = z.read(rel)
            assert len(data) == entry['bytes']
            assert hashlib.sha256(data).hexdigest() == entry['sha256'], rel
            assert sha(root/rel) == entry['sha256'], 'Source changed during packaging: '+rel
        assert hashlib.sha256(z.read('DELIVERY_MANIFEST_SHA256.json')).hexdigest() == sha(root/'DELIVERY_MANIFEST_SHA256.json')
        zipped_ev = pd.read_csv(io.BytesIO(z.read('inputs/split_manifest.csv')), float_precision='round_trip')
        zipped_ev = zipped_ev[zipped_ev.side.eq('evaluation')].sort_values('variant_id')
        for r in trials:
            zd = pd.read_csv(io.BytesIO(z.read(r['prediction_file'])), float_precision='round_trip')
            check_prediction(zd, r, zipped_ev)
    digest = sha(out)
    sha_path.write_text(digest+'  '+out.name+'\n', encoding='utf-8')
    receipt = {'status':'passed_checked_delivery','utc':now(),'zip_filename':out.name,
        'zip_sha256':digest,'zip_bytes':out.stat().st_size,'file_count_including_manifest':len(files),
        'CRC_passed':True,'all_file_SHA256_passed':True,'source_unchanged_during_packaging':True,
        'zip_prediction_readbacks':329,'metric_absolute_tolerance':1e-12,
        'total_fit_calls':1708,'confirmation':'confirmation_inputs_missing',
        'acceptance_sha256':sha(root/'FINAL_ACCEPTANCE.json'),
        'manifest_sha256':sha(root/'DELIVERY_MANIFEST_SHA256.json')}
    dump(receipt_path, receipt)
    print(receipt)

if __name__ == '__main__': main()
