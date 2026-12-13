import json,sys
from pathlib import Path
folder=Path(sys.argv[1])
cfg=json.loads((folder/'config.json').read_text())
r=json.loads((folder/'result.json').read_text())
events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
epochs=[x for x in events if x['event']=='epoch']
assert r['stop_epoch']==len(epochs) and r['valid']['hits']==r['restored_valid']['hits']
assert r['valid']['count']==125265 and r['test']['count']==214338
assert all(e['train_items']==1207179 for e in epochs)
assert max(e['valid']['hits'] for e in epochs)==r['valid']['hits']
assert cfg['seed']==int(sys.argv[2]) and cfg['width']==int(sys.argv[3]) and cfg['depth']==int(sys.argv[4])
assert cfg['architecture']=='ExtremeNoFo' and (folder/'best.pt').stat().st_size > 4*cfg['parameters']
