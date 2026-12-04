"""Read-only v11 low-budget diagnosis. No fitting or altered predictions.

All writes are below --output-root. Reconstruct training support, numerical
scaling, known source dependencies and old scores from frozen v11 material.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.stats import rankdata


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def union_components(frame):
    parent = list(range(len(frame)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a
    seen = {}
    for i, row in enumerate(frame.to_dict('records')):
        keys = [(c, str(row[c])) for c in ['pass_id', 'calendar_date',
                'joint_c1_c2_c3_numeric_sha256', 'gps_numeric_group_sha256',
                'acquisition_split_group']]
        keys += [('event', e) for e in json.loads(row['candidate_event_ids_set_json'])]
        for key in keys:
            if key in seen:
                union(i, seen[key])
            else:
                seen[key] = i
    groups = {}
    for i, label in enumerate(frame.label):
        groups.setdefault(find(i), []).append(int(label))
    return len(groups), sum(any(g) for g in groups.values()), max(map(len, groups.values()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--v11-root', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    args = p.parse_args()
    old, out = args.v11_root.resolve(), args.output_root.resolve()
    assert out != old and old not in out.parents
    out.mkdir(parents=True, exist_ok=True)
    inputs = {}
    def read_json(relative):
        path = old / relative
        inputs[relative] = sha(path)
        return json.loads(path.read_text(encoding='utf-8'))
    def read_csv(relative):
        path = old / relative
        inputs[relative] = sha(path)
        return pd.read_csv(path)
    split = read_csv('inputs/split_manifest.csv')
    assert split.variant_id.is_unique
    dev = split[split.side == 'evaluation'].copy()
    assert len(dev) == 251 and dev.label.sum() == 160
    draws = read_json('inputs/original_draws.json')
    links = read_csv('tables/final_reliability/FAMILY_MEMBER_LINKS.csv')
    matrices = {}
    for name in ['RAW', 'PCA_COMPONENT']:
        path = old / 'features' / 'matrices' / (name + '.npy')
        inputs[str(path.relative_to(old)).replace('\\', '/')] = sha(path)
        matrices[name] = np.load(path)
    split = split.set_index('variant_id', drop=False)
    rows, date_rows, feature_rows, predictions = [], [], [], []
    family = 'FAM_31a3581d4725'
    for draw in draws:
        if not draw['eligible'] or draw['alias_of']:
            rows.append(dict(draw_id=draw['draw_id'], status='alias' if draw['alias_of'] else 'invalid_single_class',
                             alias_of=draw['alias_of'], records=len(draw['training_ids']), budget=draw['budget']))
            continue
        frame = split.loc[draw['training_ids']].copy()
        assert (frame.side == 'training').all() and frame.calendar_year.eq(2014).all()
        selected = links[(links.family_id == family) & (links.draw_id == draw['draw_id']) & (links.representation == 'S')]
        assert len(selected) == 1
        trial_id = selected.trial_id.iloc[0]
        trial = read_json('trials/' + trial_id + '.json')
        if trial['status']=='reused':
            original = read_json('trials/' + trial['reused_from'] + '.json')
            trial = dict(original, **trial)
        pred = read_csv(trial['prediction_file'])
        assert pred.variant_id.is_unique and set(pred.variant_id) == set(dev.variant_id)
        check = pred.set_index('variant_id').loc[dev.variant_id]
        assert np.array_equal(check.label, dev.label)
        ap = average_precision_score(pred.label, pred.score)
        assert abs(ap - trial['metrics']['pooled_AP']) < 1e-12
        y = frame.label.to_numpy(int)
        stats = frame.groupby('calendar_date').label.agg(['size', 'first', 'nunique'])
        assert stats['nunique'].eq(1).all()
        dp = int(stats['first'].sum()); dn = len(stats)-dp
        np_, nn = int(y.sum()), int((1-y).sum()); pairs = np_*nn
        counts = stats['size'].to_dict()
        sizesp = np.asarray([counts[d] for d in frame.calendar_date[y==1]])
        sizesn = np.asarray([counts[d] for d in frame.calendar_date[y==0]])
        q = (pairs/(dp*dn*sizesp[:,None]*sizesn[None,:])).ravel()
        np.testing.assert_allclose(q.mean(), 1, rtol=0, atol=1e-12)
        mean_lambda1 = .1/(trial['effective_C']*2*pairs)
        mean_lambda2 = .9/(trial['effective_C']*2*pairs)
        ix = frame.matrix_row_index.to_numpy(int)
        evix = dev.matrix_row_index.to_numpy(int)
        x = np.c_[matrices['RAW'][ix,:136], matrices['PCA_COMPONENT'][ix,:136]].astype(float)
        xe = np.c_[matrices['RAW'][evix,:136], matrices['PCA_COMPONENT'][evix,:136]].astype(float)
        keep = x.std(0)>1e-6*np.maximum(1,np.abs(x.mean(0)))
        z = (x[:,keep]-x[:,keep].mean(0))/x[:,keep].std(0)
        ze = (xe[:,keep]-x[:,keep].mean(0))/x[:,keep].std(0)
        _, singular, vh = np.linalg.svd(z, full_matrices=False)
        tol = singular[0]*max(z.shape)*np.finfo(float).eps
        rank = int((singular>tol).sum())
        v = vh[:rank]
        residual = ze-(ze@v.T)@v
        unsupported = np.linalg.norm(residual,axis=1)/np.maximum(np.linalg.norm(ze,axis=1),1e-30)
        date_weights = np.asarray([1/(len(stats)*counts[d]) for d in frame.calendar_date])
        mdate = np.sum(date_weights[:,None]*x[:,keep],axis=0)
        sdate = np.sqrt(np.sum(date_weights[:,None]*(x[:,keep]-mdate)**2,axis=0))
        sd_ratio = sdate/x[:,keep].std(0)
        numcomponents, poscomponents, maxcomponent = union_components(frame)
        outrow = dict(draw_id=draw['draw_id'], status='valid', alias_of='',budget=draw['budget'],trial_id=trial_id,
          records=len(frame), positive_records=np_, negative_records=nn, dates=len(stats),positive_dates=dp,negative_dates=dn,
          unique_passes=frame.pass_id.nunique(), unique_waveform_hashes=frame.joint_c1_c2_c3_numeric_sha256.nunique(),
          unique_GPS_hashes=frame.gps_numeric_group_sha256.nunique(), unique_acquisition_groups=frame.acquisition_split_group.nunique(),
          conservative_components_with_dates_events_pass_sources=numcomponents,positive_components=poscomponents,max_component_records=maxcomponent,
          date_pairs=dp*dn,derived_record_pairs=pairs,mirrored_pair_rows=2*pairs,
          largest_positive_date_record_fraction=float(stats.loc[stats['first']==1,'size'].max()/np_),
          largest_negative_date_record_fraction=float(stats.loc[stats['first']==0,'size'].max()/nn),
          equal_date_positive_mass=1/dp,equal_date_negative_mass=1/dn,pair_weight_min=float(q.min()),pair_weight_max=float(q.max()),
          kish_weight_concentration_index_not_independent_pairs=float(q.sum()**2/np.sum(q*q)),
          base_C=trial['spec']['C'], effective_C=trial['effective_C'], mean_loss_lambda1=mean_lambda1,mean_loss_lambda2=mean_lambda2,
          feature_dimensions=int(keep.sum()),training_matrix_rank=rank,dimension_over_records=keep.sum()/len(frame),
          stable_rank=float(np.sum(singular**2)/singular[0]**2),effective_rank_energy=float(np.sum(singular**2)**2/np.sum(singular**4)),
          eval_max_abs_z=float(np.abs(ze).max()),eval_z_abs99=float(np.quantile(np.abs(ze),.99)),
          eval_records_any_abs_z_above10=int((np.abs(ze)>10).any(1).sum()),
          eval_outside_train_span_fraction_median=float(np.median(unsupported)),eval_outside_train_span_fraction95=float(np.quantile(unsupported,.95)),
          date_equal_scale_over_record_scale_p05=float(np.quantile(sd_ratio,.05)),date_equal_scale_over_record_scale_p95=float(np.quantile(sd_ratio,.95)),
          pooled_AP=float(ap),ROC_AUC=float(roc_auc_score(pred.label,pred.score)),active_coefficients=trial['active_coefficients'],
          date_equal_weight_AP=trial['metrics']['date_equal_weight_AP'],date_decision_AP=trial['metrics']['date_decision_AP'])
        rows.append(outrow)
        for date, row in stats.iterrows():
            part = frame[frame.calendar_date==date]
            date_rows.append(dict(draw_id=draw['draw_id'],date=date,label=int(row['first']),records=int(row['size']),
                raw_class_record_mass=row['size']/(np_ if row['first'] else nn),
                date_equal_class_pair_mass=1/(dp if row['first'] else dn),
                waveform_identities=part.joint_c1_c2_c3_numeric_sha256.nunique(),
                candidate_events=json.dumps(sorted({e for value in part.candidate_event_ids_set_json for e in json.loads(value)}))))
        for j, original_col in enumerate(np.flatnonzero(keep)):
            feature_rows.append(dict(draw_id=draw['draw_id'],original_column=int(original_col),block='RAW' if original_col<136 else 'PCA_COMPONENT',
                  within_block_column=int(original_col%136),train_sd=float(x[:,original_col].std()),
                  date_equal_scale_over_record_scale=float(sd_ratio[j]),eval_max_abs_z=float(np.abs(ze[:,j]).max())))
        for k, record in enumerate(dev.variant_id):
            predictions.append(dict(draw_id=draw['draw_id'],variant_id=record,calendar_date=dev.calendar_date.iloc[k],
                   label=int(dev.label.iloc[k]),max_abs_z=float(np.abs(ze[k]).max()),outside_train_span_fraction=float(unsupported[k]),
                   v11_score=float(check.score.iloc[k])))
    pd.DataFrame(rows).to_csv(out/'LOW_BUDGET_SUPPORT.csv',index=False)
    pd.DataFrame(date_rows).to_csv(out/'TRAINING_DATE_SUPPORT.csv',index=False)
    pd.DataFrame(feature_rows).to_csv(out/'TRAIN_ONLY_SCALE_DIAGNOSTICS.csv',index=False)
    pd.DataFrame(predictions).to_csv(out/'EVALUATION_SUPPORT_DIAGNOSTICS.csv',index=False)
    changes=read_csv('reports/final_evidence_v3/SELECTED_DATE_DIRECTION_GROUP_CHANGES.csv')
    changes.to_csv(out/'V11_DATE_DIRECTION_DAMAGE_REVIEW.csv',index=False)
    source_changes=read_csv('reports/final_evidence_v3/SELECTED_RECORD_CHANGES.csv')
    source_changes.to_csv(out/'V11_RECORD_DAMAGE_REVIEW.csv',index=False)
    # Independently recompute old score harms; group labels are reporting only.
    reference_scores = {}
    for trial_id in ['CR136_051','CR136_004','CR136_052','FR_006']:
        trial = read_json('trials/'+trial_id+'.json')
        pred = read_csv(trial['prediction_file']).set_index('variant_id').loc[dev.variant_id]
        labels, scores = pred.label.to_numpy(int), pred.score.to_numpy(float)
        rank = rankdata(-scores, method='average')
        thresholds = np.unique(scores)
        precision = {s: labels[scores>=s].mean() for s in thresholds}
        contrib = labels*np.asarray([precision[s] for s in scores])/labels.sum()
        assert abs(contrib.sum()-average_precision_score(labels,scores))<1e-12
        reference_scores[trial_id]=(rank,contrib)
    harms=[]
    for candidate,baseline in [('CR136_051','CR136_004'),('CR136_051','CR136_052'),('FR_006','CR136_051')]:
        frame=dev[['variant_id','calendar_date','direction','label']].copy()
        frame['rank_change_positive_is_better']=reference_scores[baseline][0]-reference_scores[candidate][0]
        frame['AP_contribution_delta']=reference_scores[candidate][1]-reference_scores[baseline][1]
        for grouping in ['calendar_date','direction']:
            for value,part in frame.groupby(grouping):
                harms.append(dict(candidate_trial=candidate,baseline_trial=baseline,grouping=grouping,group=value,
                   records=len(part),positive=int(part.label.sum()),AP_contribution_delta=float(part.AP_contribution_delta.sum()),
                   positive_mean_rank_improvement=float(part.loc[part.label==1,'rank_change_positive_is_better'].mean()) if part.label.sum() else None,
                   negative_mean_rank_improvement=float(-part.loc[part.label==0,'rank_change_positive_is_better'].mean()) if (part.label==0).any() else None))
    pd.DataFrame(harms).to_csv(out/'INDEPENDENTLY_RECOMPUTED_DATE_DAMAGE.csv',index=False)
    rankframe = pd.DataFrame(predictions).pivot(index='variant_id',columns='draw_id',values='v11_score').rank(ascending=False)
    rankframe.corr(method='spearman').to_csv(out/'NINE_DRAW_RANK_CORRELATION.csv')
    receipt={'task':'v11 low-budget diagnosis only; no fitting or prediction modification','source_root_alias':'v11',
      'old_inputs_sha256':inputs,'all_old_inputs_unchanged_after_read':all(sha(old/k)==v for k,v in inputs.items()),
      'valid_unique_draws':sum(r['status']=='valid' for r in rows),'fixed_eval_n':251,'fixed_eval_positive':160,
      'script_sha256':sha(Path(__file__)),'new_fit_calls':0,'outputs_sha256':{f.name:sha(f) for f in out.glob('*.csv')},
      'important_scope':'SVD and reconstructed scalers are descriptive diagnostics, not candidate predictor fits. Train span uses no evaluation labels. Evaluation diagnostics do not authorize date-specific transformations.'}
    (out/'DIAGNOSIS_RECEIPT.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':'completed','draws':receipt['valid_unique_draws'],'input_unchanged':receipt['all_old_inputs_unchanged_after_read'],'new_fit_calls':0}))


if __name__=='__main__':
    main()
