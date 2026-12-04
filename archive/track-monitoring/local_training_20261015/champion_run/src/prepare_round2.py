"""Prospectively register four stability mechanisms, not per-date score repairs."""
import argparse
from common import *
def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);a=p.parse_args();o=a.run_root.resolve()
    assert not (o/'protocol/ROUND2_STABILITY_FREEZE.json').exists()
    base=read(o/'PROTOCOL_FREEZE.json');old=read(o/'protocol/ROUND1_STABILITY_FREEZE.json')
    assert read(o/'tables/round1/READBACK_RECEIPT.json')['successful_prediction_readbacks']==252
    for f,h in old['additional_code_sha256'].items():assert sha(o/f)==h
    text=(o/'src/stability_core_r1.py').read_text()
    oldline="    if b.get('components') is not None:z=z@b['components'].T"
    newline="""    if b.get('post')=='support_asinh' and b['post_alpha']>0:z=np.arcsinh(b['post_alpha']*z)/b['post_alpha']
    if b.get('post')=='softclip8':z=8*np.tanh(z/8)
    if b.get('components') is not None:z=z@b['components'].T"""
    assert oldline in text;text=text.replace(oldline,newline)
    oldline="    b['mean']=a.mean(0);b['scale']=a.std(0);assert (b['scale']>0).all()"
    newline=oldline+"\n    b['post']=spec.get('post');b['post_alpha']=max(0.,1-len(np.unique(dates))/32.)"
    assert oldline in text;text=text.replace(oldline,newline).replace('def train(x,y,dates,unlabeled,spec,hook,full_support):','def train_single(x,y,dates,unlabeled,spec,hook,full_support):')
    text+='''\n\ndef train(x,y,dates,unlabeled,spec,hook,full_support):
    if not spec.get('ensemble_weights'):
        return train_single(x,y,dates,unlabeled,spec,hook,full_support)
    members=[];scales=[];details=[]
    for index,weights in enumerate(spec['ensemble_weights']):
        child={k:v for k,v in spec.items() if k!='ensemble_weights'}
        child['date_multiplier']=weights
        b,d=train_single(x,y,dates,unlabeled,child,hook,full_support)
        score=predict(b,x);scale=float(np.std(score))
        if scale<1e-12:scale=1.
        members.append(b);scales.append(scale);details.append(d)
    bundle={'members':members,'score_scales':scales,'spec':spec}
    return bundle,{'numerically_eligible':all(d['numerically_eligible'] for d in details),
       'ensemble_members':len(members),'ensemble_score_scales':scales,'member_fit_details':details,
       'ensemble_normalization':'training-member decision-score standard deviation only',
       'original_dimensions':x.shape[1],'retained_dimensions':members[0]['keep'].sum().item()}
'''
    (o/'src/stability_core_r2.py').write_text(text,encoding='utf-8')
    runner=(o/'src/run_stability_r1.py').read_text().replace('stability_core_r1','stability_core_r2')
    runner=runner.replace("['P01_support_sqrt','P02_support_linear','P10_training112_unlabeled_scale']","['P01_support_sqrt','P02_support_linear','P10_training112_unlabeled_scale','Q01_support_asinh']")
    oldexpr="float(np.abs(__import__('stability_core_r2').transform(b,xe)).max())"
    newexpr="max(float(np.abs(__import__('stability_core_r2').transform(member,xe)).max()) for member in b.get('members',[b]))"
    assert oldexpr in runner;runner=runner.replace(oldexpr,newexpr)
    (o/'src/run_stability_r2.py').write_text(runner,encoding='utf-8')
    methods=[{'method_id':'Q01_support_asinh','post':'support_asinh'},
       {'method_id':'Q02_softclip8','post':'softclip8'},
       {'method_id':'Q03_date_weight_bag16','bag':16},
       {'method_id':'Q04_clip8_bag16','clip_z':8.,'bag':16}]
    weight_map={};s=pd.read_csv(o/'inputs/split_manifest.csv');tr=s[s.side=='training']
    for d in base['draws']:
        dates=sorted(tr[tr.variant_id.isin(d['training_ids'])].calendar_date.unique())
        seed=20261015+int(hashlib.sha256(d['draw_id'].encode()).hexdigest()[:8],16)
        rng=np.random.default_rng(seed);weights=rng.exponential(1.,size=(16,len(dates)))
        assert (weights>0).all()
        weight_map[d['draw_id']]={'seed':seed,'weights':[dict(zip(dates,row.tolist())) for row in weights]}
    specs=[]
    for m in methods:
      for branch in ['PARALLEL','RAW']:
       for d in base['draws']:
        sp={'C':.00225,'l1_ratio':.1,'date_blend':1.,'scaler_scope':'members','model':'pair_rank',**m,
           'branch':branch,'draw_id':d['draw_id'],'training_ids':d['training_ids'],
           'trial_id':m['method_id'].split('_')[0]+'_'+branch+'_'+d['draw_id'],'stage':'round2'}
        if m.get('bag'):sp['ensemble_weights']=weight_map[d['draw_id']]['weights']
        specs.append(sp)
    plan={'utc':now(),'version':'v12_round2','source_round1_receipt_sha256':sha(o/'tables/round1/READBACK_RECEIPT.json'),
      'development_selection':'R1 all252 read; asinh low8/8 improves but full degrades,clip8 low6/8 improves full.954, stronger support regularization worsens7/8. Use four complementary fixed mechanisms; no harmed-date exceptions.',
      'trials':specs,'methods':methods,'date_weight_map':weight_map,
      'post_transform_definitions':{'support_asinh':'alpha=max(0,1-training_dates/32); z_post=asinh(alpha*z)/alpha, alpha0 identity; training-only standardized z, no test fitting',
        'softclip8':'8*tanh(z/8), identical fixed rule training/evaluation',
        'bagging':'Bayesian-bootstrap-inspired date multiplier ensemble, not subbagging:16 strictly positive exponential training-date multipliers, exact dates/records retained, class pairs renormalized to mean1, same draw weights across RAW/PARALLEL and Q03/Q04; each score / its training-only SD then arithmetic mean; SD<1e-12 uses1 and retains that member, never silently excludes it'},
      'model_eligibility':'all constituent fits numerically eligible; retain failures, do not average only favorable members',
      'information_contract':'all preprocessing only budgeted training records; no training112 unlabelled models inR2',
      'fit_ceiling_new_round':1220,'three_round1_pilots_retained_separately':True,
      'stopping':'complete72cells, all9members; freeze at most2 final candidates from full/partial tradeoff, reproduce selected one; no extra2015 parameter search',
      'additional_code_sha256':{f:sha(o/f) for f in ['src/stability_core_r2.py','src/run_stability_r2.py','src/prepare_round2.py']}}
    dump(o/'protocol/ROUND2_STABILITY_FREEZE.json',plan);print(json.dumps({'trials':len(specs),'new_fit_ceiling':1220,'weights_frozen':True}))
if __name__=='__main__':main()
