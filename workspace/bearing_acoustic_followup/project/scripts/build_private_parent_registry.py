#!/usr/bin/env python3
"""Build a LOCAL-ONLY bounded lineage registry for the 25.6-kHz archive.

The output contains sample-level identities and must not be published. Missing
membership means absent from a particular checked manifest, not never used.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from collections import Counter
from pathlib import Path

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def canon(s):return s.replace('\\','/').strip()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def keyed(rows,key):
    out={canon(r[key]):r for r in rows}
    assert len(out)==len(rows),f'duplicate key: {key}'
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--qc',type=Path,required=True)
    p.add_argument('--curated',type=Path,required=True)
    p.add_argument('--sixclass',type=Path,required=True)
    p.add_argument('--fresh',type=Path,required=True)
    p.add_argument('--historical-noise',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    full=read(args.qc); archive=keyed(full,'archive_member')
    curated=keyed(read(args.curated),'archive_member')
    six=keyed(read(args.sixclass),'source_file')
    fresh=keyed(read(args.fresh),'archive_member')
    noise=keyed(read(args.historical_noise),'source_group')
    assert len(archive)==6084 and len(curated)==4480 and len(six)==3616 and len(fresh)==136 and len(noise)==300
    assert all(set(x)<=set(archive) for x in (curated,six,fresh,noise))
    assert set(noise)<=set(six)
    guard_indices=set(range(351,356))|set(range(466,471))
    result=[]
    for parent,raw in archive.items():
        cur=curated.get(parent); historical=six.get(parent); query=fresh.get(parent); noise_row=noise.get(parent)
        if cur:
            assert cur['signal_sha256']==raw['signal_sha256'] and cur['class_id']==raw['class_id']
        if query:
            assert query['signal_sha256']==raw['signal_sha256'] and query['class_id']==raw['class_id']
        if noise_row:assert noise_row['split']==historical['split']=='test'
        result.append({'archive_member':parent,'class_id':raw['class_id'],'segment_index':raw['segment_index'],
          'curated_eightclass_role':cur['split'] if cur else 'not_in_curated_manifest',
          'historical_sixclass_role':historical['split'] if historical else 'not_in_checked_sixclass_manifest',
          'historical_balanced_noise300':'yes' if noise_row else 'not_in_checked_noise_manifest',
          'guard_query_20261206':'yes' if int(raw['segment_index']) in guard_indices else 'no',
          'early_late_query_20261206':query['temporal_region'] if query else 'not_in_checked_query_manifest'})
    assert sum(r['guard_query_20261206']=='yes' for r in result)==80
    assert sum(r['guard_query_20261206']=='yes' and r['historical_sixclass_role']!='not_in_checked_sixclass_manifest' for r in result)==60
    assert sum(r['early_late_query_20261206']!='not_in_checked_query_manifest' and r['historical_sixclass_role']!='not_in_checked_sixclass_manifest' for r in result)==102
    args.output_dir.mkdir(parents=True,exist_ok=True)
    table=args.output_dir/'PRIVATE_parent_registry.csv'
    with table.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    summary={'scope':'Only the five specified manifests; no claim of exhaustive project history.',
      'confidentiality':'Registry contains sample identities and must remain local.',
      'n_parents':len(result),'curated_roles':dict(Counter(r['curated_eightclass_role'] for r in result)),
      'sixclass_roles':dict(Counter(r['historical_sixclass_role'] for r in result)),
      'guard_sixclass_overlap':60,'early_late_sixclass_overlap':102,
      'noise_guard_overlap':sum(r['historical_balanced_noise300']=='yes' and r['guard_query_20261206']=='yes' for r in result),
      'noise_early_late_overlap':sum(r['historical_balanced_noise300']=='yes' and r['early_late_query_20261206']!='not_in_checked_query_manifest' for r in result),
      'registry_sha256':sha(table),'input_sha256':{key:sha(getattr(args,key)) for key in ('qc','curated','sixclass','fresh','historical_noise')},
      'script_sha256':sha(Path(__file__))}
    assert summary['noise_guard_overlap']==6 and summary['noise_early_late_overlap']==11
    (args.output_dir/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
