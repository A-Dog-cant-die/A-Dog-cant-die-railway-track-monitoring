"""Freeze two informative tradeoff representatives, not a claimed new AP winner."""
import argparse
from common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--run-root',required=True,type=Path);a=p.parse_args();o=a.run_root.resolve();dest=o/'protocol/FINAL_REPRODUCTION_FREEZE.json';assert not dest.exists()
 r1=read(o/'protocol/ROUND1_STABILITY_FREEZE.json');r2=read(o/'protocol/ROUND2_STABILITY_FREEZE.json')
 assert read(o/'tables/round1/READBACK_RECEIPT.json')['successful_prediction_readbacks']==252
 assert read(o/'tables/round2/READBACK_RECEIPT.json')['successful_prediction_readbacks']==72
 selected=['A_P05_PARALLEL_b100_r1','A_P07_PARALLEL_b100_r1'];trials=[]
 for id in selected:
  src=read(o/'trials'/(id+'.json'));assert src['numerically_eligible']
  trials.append({**src['spec'],'trial_id':'REPRO_'+id,'stage':'final_reproduction','force_fit':True,'comparison_trial':id})
 d={'utc':now(),'status':'development_candidates_frozen','primary_full_budget_winner':'v11 CR136_051 retained, no new full-budget improvement',
  'selected_new_representatives':selected,'selection_after_reading_2015':True,
  'selection_basis':{'A_P05_PARALLEL_b100_r1':'same-budget compromise:full AP>.95 and improved low-budget minimum/median,6/8 up notall',
                     'A_P07_PARALLEL_b100_r1':'all8 low-budget members improve all3 AP metrics, but full budget degrades; diagnostic tradeoff not new winner'},
  'all_registered_comparisons_retained':True,'independent_confirmation':'confirmation_inputs_missing',
  'trials':trials,'expected_actual_fit_calls':4,'additional_code_sha256':r1['additional_code_sha256'],
  'source_readback_sha256':{f:sha(o/f) for f in ['tables/round1/READBACK_RECEIPT.json','tables/round2/READBACK_RECEIPT.json']},
  'next_step':'no additional2015 tuning inthis round; obtain negative-date/event diversity and independent coverage',
  'script_sha256':sha(Path(__file__))}
 dump(dest,d);print(json.dumps({'frozen':selected,'new_fit_calls':4}))
if __name__=='__main__':main()
