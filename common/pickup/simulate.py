"""Isaac Sim PhysX (Kit can override the USD backend), recorded joint targets at 25 Hz. One fresh stage per trial."""
from pathlib import Path
import json, os, sys, time, math, gc
import numpy as np
import omni.physx, omni.physics.tensors as tensors
from pxr import Usd, UsdGeom, UsdUtils, UsdPhysics, PhysxSchema, Gf, Sdf, UsdShade, UsdLux, PhysicsSchemaTools
from scipy.spatial.transform import Rotation as R

OUT=Path(os.environ['OUT'])
ROBOT=Path(os.environ['ROBOT'])
ROOT=Path(os.environ['USDROOT'])
ASSETS={x['id']:x for path in [OUT/'inventory.jsonl',OUT/'ycb_inventory.jsonl'] if path.exists() for x in map(json.loads,path.read_text().splitlines())}
DEV='toy_boat_ferry'
DT=.004
SUB=10
ARMS=['/World/Left','/World/Right']
def trans(p,pos,yaw=0):
    op=UsdGeom.Xformable(p)
    op.ClearXformOpOrder()
    op.AddTranslateOp(opSuffix='initial').Set(Gf.Vec3d(*map(float,pos)))
    op.AddRotateZOp(opSuffix='initial').Set(float(yaw*180/np.pi))
def table(s):
    c=UsdGeom.Cube.Define(s,'/World/Table')
    c.CreateSizeAttr(1.)
    c.AddTranslateOp().Set(Gf.Vec3d(0.,0.,-.022))
    c.AddScaleOp().Set(Gf.Vec3f(1.44,1.1,.044))
    c.CreateDisplayColorAttr([(.5,.4,.32)])
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    PhysxSchema.PhysxCollisionAPI.Apply(c.GetPrim()).CreateContactOffsetAttr(.0008)
def import_asset(s,a):
    ref=ROOT/a['path']
    lay=ref.parent/'runnables/physics/physx.usda'
    p=UsdGeom.Xform.Define(s,'/World/Item').GetPrim()
    obj=s.DefinePrim('/World/Item/Object')
    if lay.exists():obj.GetReferences().AddReference(str(lay))
    obj.GetReferences().AddReference(str(ref))
    return p
def setup(a,xy,angle,debug=False,awake=False):
    s=Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(s,1.)
    UsdPhysics.SetStageKilogramsPerUnit(s,1.)
    UsdGeom.SetStageUpAxis(s,UsdGeom.Tokens.z)
    w=UsdGeom.Xform.Define(s,'/World')
    s.SetDefaultPrim(w.GetPrim())
    scene=UsdPhysics.Scene.Define(s,'/World/Physics')
    scene.CreateGravityDirectionAttr((0.,0.,-1.))
    scene.CreateGravityMagnitudeAttr(9.81)
    ph=PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    ph.CreateEnableGPUDynamicsAttr(False)
    ph.CreateBroadphaseTypeAttr('MBP')
    ph.CreateSolverTypeAttr('TGS')
    ph.CreateTimeStepsPerSecondAttr(round(1./DT))
    ph.CreateEnableEnhancedDeterminismAttr(True)
    table(s)
    for ix,arm in enumerate(ARMS):
        robot=s.DefinePrim(arm)
        robot.GetReferences().AddReference(str(ROBOT/'ARX.usd'))
        trans(robot,[-.3+.6*ix,-.45,0],np.pi/2)
        base=s.GetPrimAtPath(arm+'/base_link')
        if not base:raise ValueError('No X5 rigid base')
        ja=UsdPhysics.FixedJoint.Define(s,arm+'/base_link/fix')
        ja.CreateBody1Rel().SetTargets([base.GetPath()])
        ja.CreateLocalPos0Attr(Gf.Vec3f(-.3+.6*ix,-.45,0.))
        ja.CreateLocalRot0Attr(Gf.Quatf(0.70710678,0.,0.,0.70710678))
        art=PhysxSchema.PhysxArticulationAPI.Apply(base)
        art.CreateSolverPositionIterationCountAttr(16)
        art.CreateSolverVelocityIterationCountAttr(4)
        art.CreateEnabledSelfCollisionsAttr(True)
        art.CreateSleepThresholdAttr(0.0)
        for link in Usd.PrimRange(robot,Usd.TraverseInstanceProxies()):
            if link.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(link).CreateDisableGravityAttr(True)
                PhysxSchema.PhysxContactReportAPI.Apply(link).CreateThresholdAttr(0.)
            if link.HasAPI(UsdPhysics.CollisionAPI) and not link.IsInstanceProxy():
                PhysxSchema.PhysxCollisionAPI.Apply(link).CreateContactOffsetAttr(.0008)
        for j in range(1,9):
            jp=s.GetPrimAtPath(arm+'/joints/joint'+str(j))
            d=UsdPhysics.DriveAPI.Get(jp,'angular' if j<=6 else 'linear')
            d.CreateStiffnessAttr(4400*math.pi/180 if j<=6 else 2300.)
            d.CreateDampingAttr(40*math.pi/180 if j<=6 else 100.)
            d.CreateTargetPositionAttr(0. if j<=6 else .044)
            d.CreateMaxForceAttr(100.)
            jd=PhysxSchema.PhysxJointAPI.Apply(jp)
            if j<=6:
                jd.CreateArmatureAttr(.01)
                jd.CreateMaxJointVelocityAttr(5.*180./math.pi)
    p=import_asset(s,a)
    trans(p,[*xy,.001-a['bounds'][2]],angle)
    bodies=[]
    for info in a['bodies']:
        path='/World/Item/Object'+info['path'][info['path'].index('/',1):] if '/' in info['path'][1:] else '/World/Item/Object'
        b=s.GetPrimAtPath(path)
        assert b and b.HasAPI(UsdPhysics.RigidBodyAPI) and not info['kin'],(b,path)
        PhysxSchema.PhysxContactReportAPI.Apply(b).CreateThresholdAttr(0.)
        rb=PhysxSchema.PhysxRigidBodyAPI.Apply(b)
        rb.CreateSleepThresholdAttr(0.)
        rb.CreateSolverPositionIterationCountAttr(16)
        rb.CreateSolverVelocityIterationCountAttr(4)
        assert not rb.GetDisableGravityAttr().Get()
        bodies.append(path)
    if awake:
        # Per-link sleep settings alone do not disable sleeping of PhysX articulations.
        for node in Usd.PrimRange(s.GetPrimAtPath('/World/Item/Object')):
            if node.HasAPI(UsdPhysics.ArticulationRootAPI) or node.HasAPI(PhysxSchema.PhysxArticulationAPI):
                PhysxSchema.PhysxArticulationAPI.Apply(node).CreateSleepThresholdAttr(0.0)
    return s,bodies

def trial(info,actions,phase,debug=False,controller=None):
    a=ASSETS[info['name']]
    start=time.perf_counter()
    stage,paths=setup(a,info['xy'],info['angle'],awake=info.get('awake',False))
    cache=UsdUtils.StageCache.Get()
    sid=cache.Insert(stage)
    manager=omni.physx.get_physx_simulation_interface()
    sub=None
    try:
        manager.attach_stage(sid.ToLongInt())
        if debug:print("attach",time.perf_counter()-start,flush=True)
        manager.simulate(DT,0.0)
        manager.fetch_results()
        if debug:print('first step',time.perf_counter()-start,flush=True)
        sim=tensors.create_simulation_view('numpy',sid.ToLongInt())
        arm=sim.create_articulation_view('/World/*/base_link')
        assert arm.count==2 and list(arm.prim_paths)==[x+'/base_link' for x in ARMS],arm.prim_paths
        assert list(arm.shared_metatype.dof_names)==['joint'+str(i+1) for i in range(8)]
        names=list(arm.shared_metatype.link_names)
        obj=[sim.create_rigid_body_view(path) for path in paths]
        assert all(o.count==1 for o in obj)
        com=np.array([o.get_coms()[0,:3] for o in obj])
        masses=np.array([o.get_masses()[0,0] for o in obj])
        idx=np.arange(2,dtype=np.int32)
        pose=np.zeros((2,8),dtype='f')
        pose[:,6:]=.044
        arm.set_dof_positions(pose,idx)
        arm.set_dof_velocities(np.zeros_like(pose),idx)
        arm.set_dof_position_targets(pose,idx)
        for i in range(100):
            manager.simulate(DT,(i+1)*DT)
            manager.fetch_results()
        fingers=[ARMS[info['side']]+'/link'+str(j) for j in (7,8)]
        length=len(actions)*SUB
        # impulses [finger0, finger1, table support, unexpected, self], deepest penetration
        contact=np.zeros((length,6),dtype='f')
        pressure=np.zeros((length,2,len(paths)),dtype='f')
        positions=np.zeros((length,2,3),dtype='f')
        normals=np.zeros_like(positions)
        if controller is not None:
            # Capture either arm for blind policy trials. Only telemetry may use body IDs.
            both={arm+'/link'+str(7+j):(ai,j) for ai,arm in enumerate(ARMS) for j in (0,1)}
            pad_force=np.zeros((length,2,2),dtype='f')
            pad_xyz=np.zeros((length,2,2,3),dtype='f')
            pad_normal=np.zeros_like(pad_xyz)
            pad_parts=np.zeros((length,2,2,len(paths)),dtype='f')
        ids={}
        pairs=set()
        errors=[]
        def actor(i):
            if i not in ids:ids[i]=str(PhysicsSchemaTools.intToSdfPath(i))
            return ids[i]
        def callback(headers,data):
          try:
            for h in headers:
                if not h.num_contact_data:continue
                x,y=actor(h.actor0),actor(h.actor1)
                if x in paths or y in paths:
                    if x not in paths:x,y=y,x
                    if y in paths:continue
                    if y=='/World/Table':col=2
                    elif controller is not None and y in both:col=-1
                    elif y in fingers:col=fingers.index(y)
                    else:col=3
                else:
                    if 'base_link' in x+y and '/World/Table' in [x,y]:continue
                    col=3 if '/World/Table' in [x,y] else 4
                for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    d=data[j]
                    magnitude=math.sqrt(sum(u*u for u in d.impulse))/DT
                    if magnitude>.01:pairs.add((x,y))
                    contact[it,5]=max(contact[it,5],-float(d.separation))
                    if col==-1:
                        ai,fj=both[y]
                        pad_force[it,ai,fj]+=magnitude
                        pad_parts[it,ai,fj,paths.index(x)]+=magnitude
                        for k in range(3):
                            pad_xyz[it,ai,fj,k]+=d.position[k]*magnitude
                            pad_normal[it,ai,fj,k]+=d.normal[k]*magnitude
                        continue
                    if col<2:
                        pressure[it,col,paths.index(x)]+=magnitude
                        for k in range(3):
                            positions[it,col,k]+=d.position[k]*magnitude
                            normals[it,col,k]+=d.normal[k]*magnitude
                    contact[it,col]+=magnitude
          except Exception as e:
            if not errors:errors.append(str(e))
        sub=manager.subscribe_contact_report_events(callback)
        qpos=np.empty((length+1,2,8),dtype='f')
        links=np.empty((length+1,2,len(names),7),dtype='f')
        item=np.empty((length+1,len(paths),7),dtype='f')
        qpos[0]=arm.get_dof_positions()
        links[0]=arm.get_link_transforms()
        item[0]=[o.get_transforms()[0] for o in obj]
        if controller is not None:controller.setup(info,names,paths)
        for f,action in enumerate(actions):
            if controller is not None and f%controller.stride==0:
                obs=np.ones((2,7),dtype='f')
                obs[:,:6]=qpos[f*SUB,:,:6]
                if f:obs[:,6]=actions[f-1,6::7]
                pred=controller.command(f,obs.reshape(-1),links[f*SUB],item[f*SUB])
                hi=min(f+controller.stride,len(actions))
                actions[f:hi]=pred[:hi-f]
                action=actions[f]
                if not np.isfinite(action).all():raise ValueError('nonfinite policy action')

            if debug and f%60==0:print('t',f,time.perf_counter()-start,flush=True)
            a7=action.reshape(2,7)
            goal=np.hstack((a7[:,:6],np.repeat(a7[:,6:7]*.054-.010,2,axis=1)))
            for i in range(SUB):
                it=f*SUB+i
                arm.set_dof_position_targets(pose+(goal-pose)*((i+1)/SUB),idx)
                manager.simulate(DT,(it+101)*DT)
                manager.fetch_results()
                qpos[it+1]=arm.get_dof_positions()
                links[it+1]=arm.get_link_transforms()
                item[it+1]=[o.get_transforms()[0] for o in obj]
            pose=goal
        if errors:raise RuntimeError(errors[0])
        if controller is not None:
            # Pick the arm with the most bilateral contact samples in the final second.
            # In a tie prefer the one with more total finger contact.
            hits=np.sum((pad_force[-250:]>.02).all(-1),0)
            ii=int(np.argmax(hits*1e6+np.sum(pad_force,(0,2))))
            info=dict(info,layout_side=info['side'],side=ii)
            contact[:,:2]=pad_force[:,ii]
            contact[:,3]+=pad_force[:,1-ii].sum(-1)
            positions=pad_xyz[:,ii]
            normals=pad_normal[:,ii]
            pressure=pad_parts[:,ii]
            controller.finger_forces=pad_force
        positions/=np.maximum(contact[:,:2,None],1e-9)
        normals/=np.maximum(contact[:,:2,None],1e-9)
        state=np.zeros((len(actions),2,7),dtype='f')
        state[:,:,:6]=qpos[:-1:SUB,:,:6];state[0,:,6]=1.
        state[1:,:,6]=actions[:-1,6::7]
        state=state.reshape(-1,14)
        if debug:
            print('PAIRS',sorted(pairs),com,masses,flush=True)
            print('EXAMPLE',links[0,info['side'],6],names)
            for i in np.flatnonzero(np.diff(phase,append=-1)):
                ix=SUB*(i+1)
                print('phase',phase[i],i,'xyz',item[ix,0,:3].round(5),'hand',links[ix,info['side'],8,:3].round(5),'q',qpos[ix,info['side']].round(4),'contacts',contact[ix-SUB:ix].mean(0).round(5))
        print('RUN',info['name'],info['seed'],round(time.perf_counter()-start,2),'lift',round(float(item[-251:,0,2].min()-item[0,0,2]),4),'held',np.mean(contact[-250:,:2]>.02,0),'peak',contact.max(0).round(5),flush=True)
        return dict(info=json.dumps(info),action=actions,state=state,phase=phase,com=com,masses=masses,
             links=links,link_names=names,item=item,paths=paths,contact=contact,qpos=qpos,
             contact_by_body=pressure,contact_xyz=positions,contact_normals=normals,pairs=json.dumps(sorted(pairs)),runtime=time.perf_counter()-start)
    finally:
        sub=None
        manager.detach_stage()
        cache.Erase(sid)

def run(app,req):
    import traceback
    # Record tensor states directly. Bypass writing every physics step into USD.
    import carb
    from omni.physx.bindings._physx import SETTING_UPDATE_TO_USD
    settings=carb.settings.get_settings()
    print("USD_SYNC",settings.get(SETTING_UPDATE_TO_USD),flush=True)
    settings.set(SETTING_UPDATE_TO_USD,False)
    for stem in req['trials']:
      try:
        print('BEGIN',stem,flush=True)
        data=np.load(OUT/'plan'/f'{stem}.npz')
        info=json.loads(str(data['info']))
        act=data['action']
        folder='raw'
        if req.get('replay'):
            act=np.load(OUT/'actions'/f'{stem}.parquet.actions.npy')
            assert np.array_equal(act,data['action'])
            folder='replay'
        result=trial(info,act,data['phase'],req.get('debug',False))
        out=OUT/folder/f'{stem}.npz'
        temp=out.with_suffix('.tmp.npz')
        np.savez(temp,**result)
        temp.replace(out)
      except Exception:
        print('ABORT',stem,flush=True)
        traceback.print_exc()
