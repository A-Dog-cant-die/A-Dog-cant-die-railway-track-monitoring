#!/usr/bin/env python3
"""Match guard and early/late parents against historical signal manifests.

Only canonical original archive-member strings can be matched. Missing or
non-comparable keys remain unknown; multiple noise conditions may reuse parents.
"""
import argparse, csv, hashlib, json
from pathlib import Path

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def canonical(x): return x.replace('\\','/').strip()
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--qc',type=Path,required=True)
    p.add_argument('--fresh',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    guard=[r for r in read(args.qc) if int(r['segment_index']) in set(range(351,356))|set(range(466,471))]
    fresh=read(args.fresh)
    assert len(guard)==80 and len(fresh)==136
    reports=[]
    for manifest in sorted(args.runs.rglob('signal_manifest.csv')):
        data=read(manifest); columns=data[0].keys() if data else []
        key='source_group' if 'source_group' in columns else ('source_file' if 'source_file' in columns else None)
        info={'manifest':str(manifest.relative_to(args.runs)).replace('\\','/'),
              'rows':len(data),'sha256':digest(manifest)}
        if key is None:
            info['status']='no comparable canonical parent key; exposure unknown'
            reports.append(info);continue
        index={}
        for row in data: index.setdefault(canonical(row[key]),set()).add(row.get('split','unknown'))
        info.update({'status':'canonical parent member comparison','unique_parents':len(index)})
        for name,query in [('guard80',guard),('early_late136',fresh)]:
            hits=[r for r in query if canonical(r['archive_member']) in index]
            roles={}
            for row in hits:
                for role in index[canonical(row['archive_member'])]: roles[role]=roles.get(role,0)+1
            info[name]={'matched_unique_query_parents':len(hits),'roles':dict(sorted(roles.items()))}
        reports.append(info)
    result={'scope':'signal_manifest.csv descendants of the specified historical runs directory only',
      'limits':['Archive-member parent identity, not identical feature arrays or proof of current model train/query leakage.',
                'Rows without comparable parent keys cannot be classified as used or unused.',
                'Repeated noise-condition manifests can contain the same parent; counts must not be summed.'],
      'qc_sha256':digest(args.qc),'early_late_manifest_sha256':digest(args.fresh),
      'script_sha256':digest(Path(__file__)),'manifests':reports}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
