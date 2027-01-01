"""Run whole pairs from a frozen table recipe. No asynchronous cross-pair scene edits."""
import os,sys,time,json,hashlib,socket,traceback,importlib
from pathlib import Path
import numpy as np
from physics import trial
from quality import validate,world_centers,norm
D=Path(os.environ['PI'])/'named9000'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,record):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def close_initial(left,right):
    assert list(left['owner'])==list(right['owner']) and list(left['paths'])==list(right['paths'])
    diffs={}
    for name in ('item','links','qpos','initial_velocity','initial_qvel','state'):
        x=left[name];y=right[name]
        if not name.startswith('initial_'):x,y=x[0],y[0]
        diffs[name]=float(np.max(abs(x-y)))
    return diffs
def execute(path,where,meta):
    with np.load(path) as z:
        raw=dict(z)
    layout=json.loads(str(raw['layout']))
    assert layout['plan_sha256']==os.environ['EXP_PLAN_SHA256']
    assert layout['scene']==meta['scene']
    meta['layout']=layout
    checks=meta['checks']={}
    initial=None
    for mode in ['raw','replay']:
        for let in 'AB':
            tag=let+'_'+mode
            info=json.loads(str(raw[let+'info']))
            action=raw[let+'action']
            old=where/(let+'_raw.npz')
            if mode=='replay':
                with np.load(old) as z:prev=dict(z)
                assert np.array_equal(prev['action'],action)
                action=prev['action'].copy()
            assert info['episode']==layout['scene']+let and info['transit']=='cuRobo'
            print('START',tag,layout['scene'],layout['attempt'],time.time(),flush=True)
            obs=trial(layout,info,action,raw[let+'phase'])
            check=checks[tag]=validate(obs)
            if initial is None:initial=obs
            delta=close_initial(initial,obs)
            check['initial_difference']=delta
            if max(delta.values())>1.e-5:check['reasons'].append('initial_mismatch')
            if mode=='replay':
                check['state_max_diff']=float(np.max(abs(prev['state']-obs['state'])))
                check['com_max_diff_mm']=float(1000*norm(world_centers(prev)-world_centers(obs)).max())
                if check['state_max_diff']>.01 or check['com_max_diff_mm']>3:check['reasons'].append('replay_divergence')
            check['passed']=not check['reasons']
            print('QC',tag,info['episode'],check['reasons'],round(check['lowest_part_mm'],1),'mm',delta,flush=True)
            if not check['passed']:
                np.savez(where/(tag+'_failed.npz'),**obs)
                return False
            out=where/(tag+'.npz')
            np.savez(out,**obs)
            check['sha256']=sha(out)
            save(where/'progress.json',meta)
    return True
def render_pair(app,sid,folder):
    marker=folder/'physics.json'
    for tick in range(1200):
        if marker.is_file():
            try:
                meta=json.loads(marker.read_text())
                where=D/'tries'/meta['run']
                if not (where/'result.json').exists():break
            except (OSError,ValueError):pass
        time.sleep(1)
    else:raise TimeoutError('No ready physics '+sid)
    assert meta['scene']==sid and meta['outcome']=='physics_passed'
    import importlib.util
    spec=importlib.util.spec_from_file_location('named_cameras',Path(__file__).with_name('cameras.py'))
    cameras=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cameras)
    meta.update(render_node=os.environ['OMNI_NODE'],render_gpu=os.environ['PICKUP_EVAL_GPU'],render_start=time.time())
    passed=cameras.record(app,where,meta)
    meta.update(outcome='accepted' if passed else 'rejected',elapsed_s=time.time()-meta['time_start'],render_s=time.time()-meta['render_start'])
    save(where/'result.json',meta)
    if passed:
        save(folder/'accepted.json',meta)
        print('PAIR_OK',sid,where.name,meta['elapsed_s'],flush=True)
    return passed

def run(app,index):
    sid=f'S{index:03d}'
    folder=D/'scenes'/sid
    folder.mkdir(exist_ok=True)
    if (folder/'accepted.json').is_file():return True
    if os.environ.get('X5_PHYSICS_ONLY')!='1':return render_pair(app,sid,folder)
    if (folder/'physics.json').is_file():
        last=json.loads((folder/'physics.json').read_text())
        if not (D/'tries'/last['run']/'result.json').exists():return True
    def exposure(t):
        path=D/'plans'/f'{sid}_{t:03d}.npz'
        if not path.exists():return 99.
        with np.load(path) as z:
            data=json.loads(str(z['layout']))
            targets=[json.loads(str(z[k+'info']))['name'] for k in 'AB']
        risk=0.
        for pose in data['poses']:
            x,y=np.reshape(pose['box'],(2,2)).mean(0)
            if y>=238 and abs(x-320)>137:
                risk+=8. if pose['name'] in targets else 1.
            if y>297 and abs(x-320)>170:risk+=1.
        return risk
    start=int(os.environ['EXP_ATTEMPT'])
    for _ in range(750):
        if (folder/f'planned_{start}').exists(): break
        time.sleep(1)
    order=[t for t in range(start,start+10) if (D/f'plans/{sid}_{t:03d}.npz').is_file()]
    print('PLANS',sid,order,flush=True)
    order.sort(key=lambda t:(exposure(t),t))
    for t in order:
        if (folder/'physics.json').is_file():
            existing=json.loads((folder/'physics.json').read_text())
            if not (D/'tries'/existing['run']/'result.json').exists():return True
        path=D/'plans'/f'{sid}_{t:03d}.npz'
        if (folder/f'rejected_{t}').is_file():continue
        host=os.environ['OMNI_NODE'];gpu=os.environ['PICKUP_EVAL_GPU']
        where=D/'tries'/f'{sid}_{t:03d}_{host}{gpu}_{time.time_ns()}'
        where.mkdir()
        meta=dict(scene=sid,hostname=socket.gethostname(),node=host,gpu=gpu,attempt=t,time_start=time.time(),
                  plan_path=path.name,recipe_sha256=sha(path),run=where.name,outcome='started')
        save(where/'progress.json',meta)
        try:
            passed=execute(path,where,meta)
            if passed:
                meta['outcome']='physics_passed'
                save(where/'progress.json',meta)
                save(folder/'physics.json',meta)
                print('PHYSICS_OK',sid,where.name,flush=True)
                return True
            meta['outcome']='rejected'
            (folder/f'rejected_{t}').write_text(where.name)
            meta['elapsed_s']=time.time()-meta['time_start']
            save(where/'result.json',meta)
        except Exception:
            meta.update(outcome='error',traceback=traceback.format_exc())
            save(where/'result.json',meta)
            raise
    return False
