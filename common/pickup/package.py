"""LeRobot packing helpers for paired pickup."""
import shutil
import numpy as np
from export import digest

DATA3='data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet'
VIDEO3='videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4'
def duplicate(src,dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    if dst.exists():
        if digest(src)==digest(dst):return
        raise RuntimeError(f'Output already exists with different content: {dst}')
    shutil.copyfile(src,dst)
def merge(stats,all_data):
    out={}
    for k in stats[0]:
        w=np.array([r[k]['count'][0] for r in stats],np.float64)
        def array(name):return np.array([r[k][name] for r in stats],np.float64)
        mean=np.average(array('mean'),weights=w,axis=0)
        var=np.average(array('std')**2+(array('mean')-mean)**2,weights=w,axis=0)
        out[k]=dict(min=array('min').min(0).tolist(),max=array('max').max(0).tolist(),mean=mean.tolist(),
                    std=np.sqrt(var).tolist(),count=[int(w.sum())])
        if k in ['action','observation.state']:
            rows=np.concatenate([r[k] for r in all_data])
            for q in [.01,.10,.50,.90,.99]:
                out[k]['q%02d'%int(q*100)]=np.quantile(rows,q,axis=0).tolist()
    return out
