"""Read the two LeRobot formats with three future windows per trajectory."""
import os,sys,time,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pyarrow.parquet as pq,torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
torch.set_num_threads(1)
root=Path(sys.argv[1]).resolve()
rows=[json.loads(line) for line in (root/'episodes.jsonl').read_text().splitlines()]
ds=LeRobotDataset('local/omniusd-pick',root=root/'lerobot_v30',video_backend='pyav',
    delta_timestamps={'action':[t/25 for t in range(50)]},download_videos=True)
n=ds.num_episodes
assert n==len(rows) and sum(r['length'] for r in rows)==len(ds)
def run(i):
    r=rows[i]
    path=root/'lerobot_v21/data/chunk-000'/f'episode_{i:06d}.parquet'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['table_sha256']
    tab=pq.ParquetFile(path).read()
    act,obs=[torch.tensor(tab[k].combine_chunks().values.to_numpy().reshape(-1,14)) for k in ['action','observation.state']]
    assert len(tab)==r['length'] and hashlib.sha256(act.numpy().tobytes()).hexdigest()==r['action_sha256']
    for pos in [0,len(tab)//2,len(tab)-1]:
        item=ds[r['offset']+pos]
        assert item['task']==r['task'] and int(item['task_index'])==r['task_index']
        assert torch.equal(item['observation.state'],obs[pos])
        idx=torch.arange(pos,pos+50)
        assert torch.equal(item['action'],act[idx.clamp(max=len(tab)-1)])
        assert torch.equal(item['action_is_pad'],idx>=len(tab))
        assert int(item['episode_index'])==i
        for key in ('high','left_wrist','right_wrist'):
            x=item['observation.images.cam_'+key]
            assert x.shape==(3,480,640) and x.isfinite().all() and 0<=x.min()<=x.max()<=1
    return len(tab)
# Materialize shared metadata before starting independent, read-only video decodes.
count=run(0)
with ThreadPoolExecutor(int(os.environ.get('X5_READ_THREADS',5))) as pool:
    for i,num in enumerate(pool.map(run,range(1,n)),2):
        count+=num
        if i%50==0:print('READBACK',i,n,time.asctime(),flush=True)
assert count==len(ds)
proof=dict(episodes=n,frames=count,items_read=3*n,images=9*n,horizon=50,passed=True,receipts_sha256=hashlib.sha256((root/'episodes.jsonl').read_bytes()).hexdigest())
(root/'reader.json').write_text(json.dumps(proof,indent=2))
print('LeRobot',proof,flush=True)
