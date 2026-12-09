"""Install the audited frequency subsection and figures into the revised manuscript."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--manuscript-dir', type=Path, required=True)
    args = parser.parse_args()
    root, manuscript = args.analysis, args.manuscript_dir
    assert json.loads((root / 'audit.json').read_text())['status'] == 'passed'
    section = (root / 'subsection_frequency_diagnostics.tex').read_text(encoding='utf-8')
    assert r'\pending' not in section
    backups = root / 'manuscript_before'
    backups.mkdir(exist_ok=False)
    changed = []
    for name in ('experiments_revised.tex', 'm1_appendix_revised_body.tex', 'm1_appendix_revised.tex'):
        path = manuscript / name
        shutil.copy2(path, backups / name)
        changed.append({'file': name, 'before_sha256': digest(path)})
    path = manuscript / 'experiments_revised.tex'
    text = path.read_text(encoding='utf-8')
    start = text.index(r'\subsection{Frequency Trajectories and Spectral Responses}')
    end = text.index(r'\subsection{Finite-Budget Spectral-Response Approximation}', start)
    text = text[:start] + section + '\n' + text[end:]
    text = text.replace('% EXPERIMENTS WORKING DRAFT: all numerical results require fresh runs.',
                        '% EXPERIMENTS WORKING DRAFT: frequency diagnostics completed; remaining Pending entries require fresh runs.')
    path.write_text(text, encoding='utf-8')
    supplement = manuscript / 'frequency_diagnostics_supplement.tex'
    supplement.write_text(r'\section{Finite Frequency and Response Diagnostics}' + '\n'
        r'\label{apd:frequency_diagnostics}' + '\n'
        'The following diagnostics use the same validation-selected states and finite sampled dictionaries '
        'as the frequency-diagnostics subsection of the main manuscript. Singular values retained at the declared tolerance '
        'do not establish an infinite sampling or frame condition.\n'
        + (root / 'supplement_conditioning.tex').read_text(encoding='utf-8') + '\n'
        r'\begin{figure*}[t]' + '\n' + r'\centering' + '\n'
        r'\includegraphics[width=\linewidth]{fig/displacement_all_runs_paper.pdf}' + '\n'
        r'\caption{Mean absolute displacement for all ten learned-bank runs on each dataset. Lines join actual prespecified states; diamonds mark each validation-selected state at its actual epoch.}'
        + '\n' + r'\label{fig:frequency_displacement_all_runs}' + '\n' + r'\end{figure*}' + '\n', encoding='utf-8')
    path = manuscript / 'm1_appendix_revised_body.tex'
    text = path.read_text(encoding='utf-8')
    include = r'\input{frequency_diagnostics_supplement}'
    assert include not in text
    path.write_text(text.rstrip() + '\n\n' + include + '\n', encoding='utf-8')
    path = manuscript / 'm1_appendix_revised.tex'
    text = path.read_text(encoding='utf-8')
    text = text.replace(r'\usepackage{url,cite,hyperref}',
                        r'\usepackage{url,cite,hyperref}' + '\n' + r'\usepackage{graphicx,booktabs,adjustbox}')
    path.write_text(text, encoding='utf-8')
    for name in ('frequency_trajectories', 'full_spectral_responses', 'band_energy_fractions', 'displacement_all_runs'):
        target = manuscript / 'fig' / (name + '_paper.pdf')
        assert not target.exists(), target
        shutil.copy2(root / 'figures' / target.name, target)
    for row in changed:
        row['after_sha256'] = digest(manuscript / row['file'])
    receipt = {'status': 'complete', 'changed': changed, 'new_supplement_sha256': digest(supplement),
               'frequency_section_pending': False, 'other_pending_sections_unchanged': True,
               'tex_compilation': 'not performed; no local TeX compiler available'}
    (root / 'manuscript_integration.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print('MANUSCRIPT_INTEGRATED', manuscript)


if __name__ == '__main__':
    main()
