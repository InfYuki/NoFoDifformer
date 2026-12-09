"""Install only the completed finite-budget subsection and its supplemental assets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',type=Path,required=True)
    parser.add_argument('--manuscript-dir',type=Path,required=True)
    args=parser.parse_args();root=args.analysis;paper=args.manuscript_dir
    assert json.loads((root/'audit.json').read_text())['status']=='passed'
    section=(root/'subsection_synthetic.tex').read_text(encoding='utf-8')
    assert r'\pending' not in section and 'TODO-EXP-4' not in section
    backup=root/'manuscript_before';backup.mkdir(exist_ok=False)
    changed=[]
    for name in ('experiments_revised.tex','m1_appendix_revised_body.tex'):
        p=paper/name;shutil.copy2(p,backup/name)
        changed.append({'file':name,'before_sha256':digest(p)})
    p=paper/'experiments_revised.tex';text=p.read_text(encoding='utf-8')
    start=text.index(r'\subsection{Finite-Budget Spectral-Response Approximation}')
    end=text.index(r'\subsection{Sensitivity and Numerical Conditioning}',start)
    text=text[:start]+section+'\n'+text[end:]
    text=text.replace('frequency diagnostics completed; remaining Pending entries',
                      'frequency diagnostics and finite-budget approximation completed; remaining Pending entries')
    p.write_text(text,encoding='utf-8')
    supplement=paper/'synthetic_approximation_supplement.tex'
    assert not supplement.exists()
    shutil.copy2(root/'synthetic_approximation_supplement.tex',supplement)
    p=paper/'m1_appendix_revised_body.tex';text=p.read_text(encoding='utf-8')
    include=r'\input{synthetic_approximation_supplement}'
    assert include not in text
    p.write_text(text.rstrip()+'\n\n'+include+'\n',encoding='utf-8')
    for name in ('rmse_vs_frequency_budget','rmse_vs_parameter_count','max_error_vs_frequency_budget','selected_response_fits'):
        source=root/'figures'/(name+'_paper.pdf')
        target=paper/'fig'/('synthetic_'+name+'_paper.pdf')
        assert not target.exists()
        shutil.copy2(source,target)
    for row in changed: row['after_sha256']=digest(paper/row['file'])
    receipt={'status':'complete','changed':changed,'completed_section_pending':0,
        'backup':str(backup),'other_sections_unchanged':True,
        'tex_compilation':'not performed; no local TeX compiler available'}
    (root/'manuscript_integration.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('SYNTHETIC_MANUSCRIPT_INTEGRATED',paper)


if __name__=='__main__':
    main()
