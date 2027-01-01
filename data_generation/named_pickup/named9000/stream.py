"""Validate the verified pairs, cache policy images and export equivalent v2.1 and v3.0 datasets."""
import os,sys,json,hashlib,time
from pathlib import Path
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from export import digest,save_json
from export import episode_table,stats,episode_paths,CAMERAS,FEATURES,FPS,DATA,VIDEO
from images import read_mp4
from package import merge,duplicate,DATA3,VIDEO3
from quality import validate
def reviewed_prompt(e):return e['prompt_draft']
D=Path(os.environ['PI'])/'named9000'
plan=json.loads((D/'plan.json').read_text())
PLAN_SHA=digest(D/'plan.json')
assert PLAN_SHA==json.loads((D/'checks/distribution.json').read_text())['plan_sha256']
assert len(plan['scenes'])==4500 and len(plan['episodes'])==9000
def unpack(e):
    sid=e['scene'];stem=e['episode'];let=e['order']
    proof=D/'scenes'/sid/'accepted.json'
    report=json.loads(proof.read_text())
    assert report['outcome']=='accepted' and report['scene']==sid
    w=D/'tries'/report['run']
    assert report==json.loads((w/'result.json').read_text())
    assert [p['name'] for p in report['layout']['poses']]==plan['scenes'][int(sid[1:])-1]['objects']
    assert report['layout']['plan_sha256']==PLAN_SHA
    assert digest(D/'plans'/report['plan_path'])==report['recipe_sha256']
    for mode in ('raw','replay'):
        key=let+'_'+mode
        src=w/(key+'.npz')
        assert digest(src)==report['checks'][key]['sha256']
        with np.load(src) as z:trace=dict(z)
        assert validate(trace)['passed'] and report['checks'][key]['passed']
        info=json.loads(str(trace['info']))
        assert info['name']==e['asset_id'] and info['episode']==stem and info['prompt']==e['prompt_draft']
        assert info['side']==int(e['arm_plan']=='right') and info['transit']=='cuRobo'
        if mode=='raw':raw=trace
        else:assert np.array_equal(raw['action'],trace['action'])
    n=len(raw['state'])
    meta=report['video'][let]
    assert not meta['reasons'] and meta['frames']==n
    cache=D/'rgb_cache';cache.mkdir(exist_ok=True)
    data=dict(stem=stem,name=info['name'],task=reviewed_prompt(e),side=info['side'],length=n,run=w.name,
              action_sha256=hashlib.sha256(raw['action'].tobytes()).hexdigest(),proof_sha256=digest(proof),
              cache=[],videos={},stats={},state_sha256=hashlib.sha256(raw['state'].tobytes()).hexdigest())
    for i,k in enumerate(CAMERAS):
        path=w/let/(k.split('cam_')[-1]+'.mp4')
        low,stat,feat=read_mp4(path,n)
        assert feat['sha256']==meta['hashes'][path.name]
        assert feat['min_light']>=1 and feat['max_light']<=254 and feat['min_detail']>1
        if i==0 or i==info['side']+1:assert feat['max_change']>=1,(k,stem,feat)
        dest=cache/f'{stem}-{i}.npy'
        tmp=dest.with_suffix('.tmp.npy')
        np.save(tmp,low)
        tmp.replace(dest)
        data['cache'].append(digest(dest))
        data['videos'][k]=feat
        data['stats'][k]=stat
    print('READ',stem,n,data['task'],flush=True)
    return data
def read(p):return json.loads(p.read_text())
def final_video(root,key,index):
    return root/'lerobot_v30'/VIDEO3.format(video_key=key,chunk_index=0,file_index=index)
def commit_videos(r,src,root,index):
    for k in CAMERAS:
        dest=final_video(root,k,index)
        if not dest.exists():
            tmp=dest.with_suffix('.copy.mp4')
            tmp.parent.mkdir(parents=True,exist_ok=True)
            import shutil
            shutil.copyfile(src(k),tmp)
            assert digest(tmp)==r['videos'][k]['sha256']
            tmp.replace(dest)
        assert digest(dest)==r['videos'][k]['sha256']
