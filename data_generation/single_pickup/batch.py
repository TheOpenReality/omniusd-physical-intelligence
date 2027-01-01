"""Seeded, independent layouts. No per-asset special cases."""
import json
import numpy as np
from plan import CAT, OUT, generate, store
from motion import Transit
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import argparse
def layout(a,i,seed):
    rng=np.random.default_rng(seed)
    side=i%2
    # Independent jitter inside a stratified 2-D workspace and across yaw bins.
    xy0=np.array([(1 if side else -1)*(.121+.153*(((i//2*3)%5)+rng.uniform(.06,.94))/5),-.233+.125*(((i//2*2+2*side)%5)+rng.uniform(.08,.92))/5])
    angle=((i*7%10)+rng.uniform(.1,.9))/10*np.pi-np.pi/2
    angle+=np.pi*(rng.integers(2))
    center=(np.array(a['bounds'][:3])+np.array(a['bounds'][3:]))*.5
    xy=xy0-R.from_euler('z',angle).apply(center)[:2]
    return side,xy.tolist(),float(angle)
def candidates(a,seed):
    vals=json.load(open(OUT/'candidates'/(a['id']+'.json')))['candidates']
    rng=np.random.default_rng(seed+765)
    return sorted(vals,key=lambda c:-c['score']+rng.normal(0,.032)+.04*max(0,1-(c['local'][2]-a['bounds'][2])/.010))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('group',choices=['omni','target','test'])
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--count',type=int,default=10)
    ap.add_argument('--offset',type=int,default=0)
    ap.add_argument('--attempt',type=int,default=0)
    ap.add_argument('--names',nargs='+',required=True)
    ap.add_argument('--prefix',default=None)
    args=ap.parse_args()
    t=Transit()
    pref=args.prefix or args.group
    entries=[]
    success=[]
    for j,n in enumerate(args.names):
        a=CAT[n]
        for i in range(args.start,args.start+args.count):
            seed={'omni':30000,'target':80000,'test':100000}[args.group]+(j+args.offset)*250+i
            side,xy,angle=layout(a,i,seed)
            candidates0=candidates(a,seed)
            stem=f'{pref}_{j+args.offset:02d}_{i:03d}_r{args.attempt}'
            entry=dict(stem=stem,name=n,xy=xy,angle=angle,side=side,seed=seed,errors=[])
            for k,c in enumerate(candidates0[args.attempt:args.attempt+5]):
                try:
                    data=generate(a,c,side,xy,angle,t,seed)
                    assert not (OUT/'plan'/f'{stem}.npz').exists(),stem
                    data[0]['awake']=True
                    store(stem,data);entry['planned']=True;entry['rank']=k+args.attempt
                    success.append(stem)
                    break
                except ValueError as e:entry['errors'].append(str(e))
            print(stem,n,entry.get('planned',False),entry['errors'],flush=True)
            entries.append(entry)
    out=OUT/'plan'/f'{pref}_{args.offset}_{args.start}_{args.attempt}.json'
    out.write_text(json.dumps(entries,indent=2))
    print('Planning count',len(success),len(entries))
if __name__=='__main__':main()
