"""Bounded input-anchor refresh and official public metadata, no waveform scan."""
from pathlib import Path
import argparse,hashlib,json,os,sys,datetime,time
import pandas as pd
import requests

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project-root',required=True);ap.add_argument('--prior-root',required=True);ap.add_argument('--output-root',required=True);a=ap.parse_args()
    root=Path(a.project_root).resolve();prior=Path(a.prior_root).resolve();out=Path(a.output_root).resolve();out.mkdir(parents=True,exist_ok=True);(out/'public_metadata').mkdir(exist_ok=True)
    before=pd.read_csv(prior/'generalization/local_diagnostic/INPUT_ANCHOR_DELTA.csv');checks=[]
    for row in before.to_dict('records'):
        p=root/row['path'];h=sha(p) if p.exists() else None;checks.append({'path':row['path'],'v11_sha256':row['current_sha256'],'v12_sha256':h,'unchanged':h==row['current_sha256']})
    pd.DataFrame(checks).to_csv(out/'INPUT_ANCHOR_DELTA.csv',index=False)
    old=pd.read_csv(prior/'generalization/local_diagnostic/V7_SOURCE_DELTA.csv');oldchecks=[]
    for row in old.to_dict('records'):
        p=root/row['path'];h=sha(p) if p.exists() else None;oldchecks.append({'path':row['path'],'v11_sha256':row['current_sha256'],'v12_sha256':h,'unchanged':h==row['current_sha256']})
    pd.DataFrame(oldchecks).to_csv(out/'KNOWN_SOURCE_DELTA.csv',index=False)
    known={r['path']:r['v12_sha256'] for r in checks+oldchecks};found=[]
    tokens=['maintenance','schedule','track_log','new_batch','new_source','new_data','sensor','metadata','dictionary','data_dict','source_index','source_manifest','record_index','record_manifest','pass_inventory']
    for d,dirs,files in os.walk(root):
        dirs[:]=[n for n in dirs if not(n.startswith('.') or n.startswith('rail_') or n.startswith('region5_') or n in ['node_modules','__pycache__','accelerometer_data','gps_data'])]
        for name in files:
            p=Path(d)/name;lo=name.lower();rel=p.relative_to(root).as_posix()
            if not(name in ['README.txt','obj_dict.mat','track_logs.csv'] or any(t in lo for t in tokens) and p.suffix.lower() in ['.csv','.json','.md','.txt','.pdf','.xlsx','.xls']):continue
            if p.stat().st_size>50_000_000:continue
            h=sha(p);found.append({'path':rel,'bytes':p.stat().st_size,'sha256':h,'known_same':known.get(rel)==h,'interpretation':'existing_source_anchor' if known.get(rel)==h else 'requires_content_classification'})
    pd.DataFrame(found).to_csv(out/'BOUNDED_DISCOVERY.csv',index=False)
    # Source files read, not imported; external sample-rate upstream is absent.
    source_paths=[]
    for d,dirs,files in os.walk(root):
        dirs[:]=[n for n in dirs if not(n.startswith('.') or n.startswith('rail_') or n.startswith('region5_') or n in ['node_modules','__pycache__','accelerometer_data','gps_data'])]
        for name in files:
            p=Path(d)/name
            if p.suffix.lower() in ['.m','.py'] and p.stat().st_size<2_000_000:
                try:text=p.read_text(encoding='utf-8',errors='replace')
                except OSError:continue
                hits=[{'line':i+1,'text':l.strip()} for i,l in enumerate(text.splitlines()) if any(t in l for t in ['acc_samp','function pass','function obj','(sa,',' sa,','sa =','sa='])]
                if hits:source_paths.append({'path':p.relative_to(root).as_posix(),'sha256':sha(p),'hits':hits})
    dump(out/'SAMPLING_SOURCE_LINES.json',source_paths)
    downloads=[]
    for sid,url in [('corrugation_metadata','https://zenodo.org/api/records/16569018'),('bridge_metadata','https://zenodo.org/api/records/19046962')]:
        file=out/'public_metadata'/f'{sid}.json';t=time.perf_counter()
        try:
            response=requests.get(url,timeout=40);response.raise_for_status();data=response.json();file.write_bytes(response.content);downloads.append({'id':sid,'url':url,'status':'success','bytes':len(response.content),'sha256':sha(file),'seconds':time.perf_counter()-t})
            if sid=='corrugation_metadata':
                for f in data['files']:
                    if f['key']=='README.pdf':
                        url2=f['links']['self'];r=requests.get(url2,timeout=40);r.raise_for_status();target=out/'public_metadata/CORRUGATION_README.pdf';target.write_bytes(r.content);checksum='md5:'+hashlib.md5(r.content).hexdigest();assert checksum==f['checksum'];downloads.append({'id':'corrugation_readme','url':url2,'status':'success','bytes':len(r.content),'official_checksum':f['checksum'],'checksum_passed':True,'sha256':sha(target)})
                        sys.path.insert(0,str(out/'.pdfdeps'));from pypdf import PdfReader
                        reader=PdfReader(target);(out/'public_metadata/CORRUGATION_README.txt').write_text('\n\n'.join(p.extract_text() for p in reader.pages),encoding='utf-8')
        except Exception as e:downloads.append({'id':sid,'url':url,'status':'failed','error':repr(e),'seconds':time.perf_counter()-t})
        dump(out/'public_metadata/DOWNLOAD_RECEIPTS.json',downloads)
    dump(out/'QUALIFICATION_DELTA_RECEIPT.json',{'status':'completed_bounded_discovery','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'code_sha256':sha(__file__),'input_anchors':len(checks),'changed_anchors':sum(not r['unchanged'] for r in checks),'known_sources':len(oldchecks),'changed_known_sources':sum(not r['unchanged'] for r in oldchecks),'discovered_small_sources':len(found),'new_or_unclassified':sum(not r['known_same'] for r in found),'raw_library_waveform_scan':False,'limits':'Bounded current workspace original-source folders only; generated rail_/region5_ roots, binary waveforms/GPS and >50MB files excluded; not whole-computer absence proof','model_fits':0,'confirmation_predictions':0,'paper_parser':'pypdf 6.1.3 in separate .pdfdeps directory; global/shared environment untouched'})
if __name__=='__main__':main()
