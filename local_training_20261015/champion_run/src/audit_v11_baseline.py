"""Read-only independent acceptance of the archived v11 baseline.

No legacy modules are imported and no model is fitted. SHA/CRC, cohort,
member signatures and metric definitions are checked from serialized files.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def signature(ids):
    return hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()


def metrics(df):
    assert df.variant_id.is_unique and len(df) == 251
    y = df.label.to_numpy(dtype=int)
    s = df.score.to_numpy(dtype=float)
    assert int(y.sum()) == 160 and np.isfinite(s).all()
    assert df.groupby('calendar_date').label.nunique().eq(1).all()
    weight = (1 / df.calendar_date.map(df.calendar_date.value_counts())).to_numpy()
    date = df.groupby('calendar_date').agg(label=('label', 'first'), score=('score', lambda x: x.iloc[0] if x.eq(x.iloc[0]).all() else x.mean()))
    assert len(date) == 56 and date.label.sum() == 36
    threshold = np.sort(s)[-26]
    above, tie = s > threshold, s == threshold
    selection = above.astype(float) + tie * (26 - above.sum()) / tie.sum()
    return dict(pooled_AP=float(average_precision_score(y, s)), ROC_AUC=float(roc_auc_score(y, s)),
                date_equal_weight_AP=float(average_precision_score(y, s, sample_weight=weight)),
                date_decision_AP=float(average_precision_score(date.label, date.score)),
                top26_negative_weight=float(selection[y == 0].sum()), n=251, positive=160,
                dates=56, positive_dates=36, prevalence=float(y.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project-root', required=True, type=Path)
    ap.add_argument('--v11-root', required=True, type=Path)
    ap.add_argument('--archive', required=True, type=Path)
    ap.add_argument('--output-root', required=True, type=Path)
    args = ap.parse_args()
    project, old, archive, out = (x.resolve() for x in (args.project_root, args.v11_root, args.archive, args.output_root))
    audit = out / 'audit'
    audit.mkdir(parents=True, exist_ok=True)
    assert not (audit / 'BASELINE_ACCEPTANCE.json').exists()
    archive_receipt = read(archive.with_suffix('.RECEIPT.json'))
    archive_sha = sha(archive)
    assert archive_sha == archive_receipt['archive_sha256']
    assert archive_sha == archive.with_suffix('.SHA256.txt').read_text().split()[0]
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        manifest = read_manifest = json.loads(z.read(old.name + '/SHA256_MANIFEST.json'))
        entries = {x['path']: x for x in manifest['files']}
        assert len(entries) == len(manifest['files']) == archive_receipt['manifest_files']
        for rel, entry in entries.items():
            data = z.read(old.name + '/' + rel)
            assert len(data) == entry['bytes'] and hashlib.sha256(data).hexdigest() == entry['sha256'], rel
    verified = {}
    def verify_local(rel):
        actual = sha(old / rel)
        assert actual == entries[rel]['sha256'], rel
        verified[rel] = actual
        return actual
    for rel in ['FINAL_ACCEPTANCE.json', 'INPUT_SHA256.json', 'PROTOCOL_FREEZE.json',
                'protocol/FINAL_RELIABILITY_FREEZE.json', 'tables/final_reliability/FAMILY_MEMBER_LINKS.csv',
                'tables/final_reliability/ALL_SOURCE_DRAW_DISPOSITIONS.csv']:
        verify_local(rel)
    accepted = read(old / 'FINAL_ACCEPTANCE.json')
    for rel, expected in accepted['audit_evidence_sha256'].items():
        assert verify_local(rel) == expected
    inputs = read(old / 'INPUT_SHA256.json')
    for rel, expected in inputs['portable_files'].items():
        assert verify_local(rel) == expected
    external = {}
    for rel, expected in inputs['external_files'].items():
        external[rel] = sha(project / rel)
        assert external[rel] == expected, rel
    population = pd.read_csv(old / 'inputs/split_manifest.csv', float_precision='round_trip')
    assert population.variant_id.is_unique
    train = population[population.side.eq('training')].set_index('variant_id')
    evaluation = population[population.side.eq('evaluation')].sort_values('variant_id').reset_index(drop=True)
    assert len(train) == 112 and train.label.sum() == 91 and train.calendar_date.nunique() == 32
    assert len(evaluation) == 251 and evaluation.label.sum() == 160
    assert not set(train.index).intersection(evaluation.variant_id)
    member_rows, canonical = [], {}
    draws = read(old / 'inputs/original_draws.json')
    for draw in draws:
        ids = draw['training_ids']
        assert len(ids) == len(set(ids)) and set(ids).issubset(train.index)
        members = train.loc[ids]
        sig = signature(ids)
        assert sig == draw['member_signature']
        assert len(members) == draw['variants'] and members.label.sum() == draw['positive']
        assert (members.label == 0).sum() == draw['negative']
        assert members.calendar_date.nunique() == draw['dates']
        assert sorted(members.calendar_date.unique()) == json.loads(draw['date_members_json'])
        eligible = bool(members.label.nunique() == 2)
        assert eligible == draw['eligible']
        if not eligible:
            disposition, canonical_id = 'invalid_single_class', ''
        elif sig in canonical:
            disposition, canonical_id = 'alias_same_members', canonical[sig]
            assert draw['alias_of'] == canonical_id
        else:
            disposition, canonical_id = 'unique_valid', draw['draw_id']
            canonical[sig] = canonical_id
            assert not draw['alias_of']
        member_rows.append(dict(draw_id=draw['draw_id'], budget=draw['budget'], training_signature=sig,
                                training_n=len(members), training_positive=int(members.label.sum()),
                                training_dates=members.calendar_date.nunique(), disposition=disposition,
                                canonical_draw_id=canonical_id))
    assert len(draws) == 12 and len(canonical) == 9
    links = pd.read_csv(old / 'tables/final_reliability/FAMILY_MEMBER_LINKS.csv')
    main_links = links[(links.family_id == 'FAM_31a3581d4725') & (links.representation == 'S')]
    assert len(main_links) == 9 and set(main_links.draw_id) == set(canonical.values())
    result_rows = []
    for tid in ['CR136_051'] + main_links.trial_id.tolist():
        receipt_path = f'trials/{tid}.json'
        verify_local(receipt_path)
        receipt = read(old / receipt_path)
        spec = receipt['spec']
        assert spec['representation'] == 'S' and spec['branch'] == 'PCA_COMPONENT'
        assert spec['C'] == .00225 and spec['l1_ratio'] == .1 and spec['dimensions'] == 136
        assert spec['input_mode'] == 'parallel' and spec['objective'] == 'date_pair_equal'
        assert spec['solver'] == 'pair_logistic_split_nonnegative_lbfgsb_v1'
        draw = next(x for x in draws if x['draw_id'] == spec['draw_id'])
        assert spec['training_ids'] == draw['training_ids']
        assert spec['training_signature'] == signature(spec['training_ids'])
        for branch in receipt['matrix_sha256'].values():
            for rel, expected in branch.items():
                assert verify_local(rel) == expected
        for field in ['prediction_file', 'model_file']:
            assert verify_local(receipt[field]) == receipt[field.replace('_file', '_sha256')]
        pred = pd.read_csv(old / receipt['prediction_file'], float_precision='round_trip')
        assert pred.variant_id.tolist() == evaluation.variant_id.tolist()
        prediction_trial_id = receipt.get('reused_from', tid)
        assert pred.trial_id.eq(prediction_trial_id).all()
        if prediction_trial_id != tid:
            verify_local(f'trials/{prediction_trial_id}.json')
            source_receipt = read(old / f'trials/{prediction_trial_id}.json')
            assert source_receipt['prediction_sha256'] == receipt['prediction_sha256']
            for key in ['training_ids', 'branch', 'input_mode', 'representation', 'dimensions', 'C', 'l1_ratio', 'objective', 'solver']:
                assert source_receipt['spec'][key] == spec[key], (tid, key)
        for col in pred.columns:
            if col in evaluation.columns:
                assert pred[col].tolist() == evaluation[col].tolist(), (tid, col)
        calculated = metrics(pred)
        for key, value in calculated.items():
            assert np.isclose(value, receipt['metrics'][key], rtol=0, atol=1e-12), (tid, key)
        result_rows.append(dict(trial_id=tid, draw_id=spec['draw_id'], training_signature=spec['training_signature'],
                                training_n=len(spec['training_ids']), prediction_sha256=receipt['prediction_sha256'],
                                **calculated))
    assert np.isclose(result_rows[0]['pooled_AP'], .9588539637327398, rtol=0, atol=1e-12)
    pd.DataFrame(member_rows).to_csv(audit / 'ORIGINAL_MEMBER_DISPOSITIONS.csv', index=False)
    pd.DataFrame(result_rows).to_csv(audit / 'V11_PRIMARY_NINE_DRAW_METRICS.csv', index=False, float_format='%.17g')
    result = dict(status='passed', utc=datetime.now(timezone.utc).isoformat(),
                  archive_filename=archive.name, archive_sha256=archive_sha, archive_bytes=archive.stat().st_size,
                  archive_CRC_passed=True, archive_all_member_SHA256_passed=True, archive_manifest_files=len(entries),
                  old_audits_reused_after_file_SHA_verification=list(accepted['audit_evidence_sha256']),
                  raw_waveforms_rescanned=False, training_population=[112,91,32], evaluation_population=[251,160,56,36],
                  baseline_trial='CR136_051', baseline_metrics=result_rows[0],
                  original_draws=12, unique_valid_members=9, invalid_single_class=['b010_r1'],
                  aliases={'b100_r2':'b100_r1','b100_r3':'b100_r1'},
                  local_v11_verified_sha256=verified, external_input_sha256=external,
                  independent_metric_recalculations=len(result_rows), classifier_fit_calls=0,
                  caveat='2015 is adaptive development data; these are 9 members evaluated on the same 251 records, not independent validation.',
                  script_sha256=sha(__file__), software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__))
    for name in ['ORIGINAL_MEMBER_DISPOSITIONS.csv', 'V11_PRIMARY_NINE_DRAW_METRICS.csv']:
        result.setdefault('output_sha256', {})[name] = sha(audit / name)
    (audit / 'BASELINE_ACCEPTANCE.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','archive_sha256','archive_manifest_files','unique_valid_members','independent_metric_recalculations','classifier_fit_calls']}))


if __name__ == '__main__':
    main()
