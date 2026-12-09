"""Finalize complete synthetic sweep and archive checkpoint-backed records."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

import numpy as np
import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    args=parser.parse_args()
    while not all((args.input/f'nf{nf:02d}/manifest.json').exists()
                  and json.loads((args.input/f'nf{nf:02d}/manifest.json').read_text())['status']=='complete'
                  for nf in (4,8,16,32)):
        time.sleep(30)
    checked=0
    rows=[]
    for p in sorted(args.input.glob('nf*_k*/*/audit.json')):
        a=json.loads(p.read_text());assert a['status']=='passed'
        for name,sha in a['files_sha256'].items():
            assert digest(p.parent/name)==sha,(p,name)
        checked+=1
        rows.extend(json.loads((p.parent/'results.json').read_text()))
    assert checked==32 and len(rows)==1280
    conversions=[]
    for path in sorted(args.input.glob('nf*_k*/*/*.pt')):
        state=torch.load(str(path),map_location='cpu')
        if isinstance(state,list):
            arrays={f'lr{i}__{key}':tensor.numpy() for i,group in enumerate(state) for key,tensor in group.items()}
        else:
            arrays={key:tensor.numpy() for key,tensor in state.items()}
        target=path.with_suffix('.npz')
        np.savez_compressed(str(target),**arrays)
        conversions.append({'file':target.relative_to(args.input).as_posix(),'sha256':digest(target),
            'source_pt':path.relative_to(args.input).as_posix(),'source_pt_sha256':digest(path)})
    (args.input/'numpy_checkpoint_manifest.json').write_text(json.dumps({'status':'complete','files':conversions},indent=2)+'\n')
    subprocess.run([sys.executable,'-u','-m','synthetic_approximation.linear_reference','--input',str(args.input)],check=True)
    (args.input/'completion.json').write_text(json.dumps({'status':'complete','conditions':checked,
        'candidate_runs':3840,'selected_test_runs':len(rows),'all_checkpoint_hashes_checked':True},indent=2)+'\n')
    project=Path(__file__).resolve().parents[1]
    for p in [*sorted((project/'synthetic_approximation').glob('*.py')),
              project/'ablations/models.py',project/'models/model_DTGFKAN.py']:
        target=args.input/'source'/p.relative_to(project)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(str(p),str(target))
    archive=args.input/'complete_records.tar.gz'
    with tarfile.open(str(archive),'w:gz') as z:
        for p in sorted(args.input.rglob('*')):
            if p.is_file() and p.suffix in ('.pt','.json','.npz','.py','.log'):
                z.add(str(p),arcname=p.relative_to(args.input).as_posix())
    manifest={'status':'complete','sha256':digest(archive),'bytes':archive.stat().st_size,
              'conditions':32,'candidate_runs':3840,'selected_test_runs':1280,'checkpoints_included':True}
    (args.input/'archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('SYNTHETIC_RECORDS_READY',json.dumps(manifest),flush=True)


if __name__=='__main__':
    main()
