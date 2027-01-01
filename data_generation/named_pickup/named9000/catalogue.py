"""Create per-episode summaries after raw and replay checks."""
import csv
from stream import D, read, digest

def write_sheet(file,rows):
    with file.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summaries(r):
    f=D.parent/r['source']/'scenes'/r['stem'][:-1]/'accepted.json'
    rec=read(f)
    assert digest(f)==r['proof_sha256'] and rec['outcome']=='accepted' and rec['run']==r['run']
    letter=r['stem'][-1]
    a,b=[rec['checks'][letter+'_'+key] for key in ('raw','replay')]
    assert a['name']==b['name']==r['name'] and a['passed'] and b['passed']
    assert not a['reasons'] and not b['reasons']
    for c in (a,b):
        assert c['lowest_part_mm']>100 and c['other_drift_mm']<=5 and c['contact_samples']==250
    v=rec['video'][letter]
    assert len(v['first_pixels'])==10 and min(v['first_pixels'])>=40
    assert v['initial_head_pixels']>=100 and v['wrist_peak']>=256 and not v['reasons']
    assert len(set(p['name'] for p in rec['layout']['poses']))==10
    return dict(episode=r['source_id'],source=r['source'],layout=r['source_id'][:-1],asset=r['name'],
      prompt=r['task'],arm=['left','right'][r['side']],frames=r['length'],min_target_cm=round(a['lowest_part_mm']*.1,3),
      max_other_drift_mm=round(a['other_drift_mm'],3),finger_samples=a['contact_samples'],head_visible_pixels=v['initial_head_pixels'],
      replay_max_com_difference_mm=round(b['com_max_diff_mm'],4),node=rec['node'],run=r['run'],order=letter,
      original_prompt=r['draft'],action_sha256=r['action_sha256'])
