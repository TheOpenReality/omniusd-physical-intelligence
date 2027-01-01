"""cuRobo free-space transit from home to a Cartesian pregrasp. Deterministic vertical approach follows."""
import os, time
from pathlib import Path
import numpy as np
import yaml
import torch
from curobo.batch_motion_planner import MotionPlannerCfg
from curobo.motion_planner import MotionPlanner
from curobo.types import DeviceCfg,JointState

class Transit:
 def __init__(self):
    robot=Path(os.environ['ROBOT'])
    kin=yaml.safe_load((robot/'curobo.yml').read_text())['robot_cfg']['kinematics']
    kin={k:v for k,v in kin.items() if k in 'format_version base_link tool_frames collision_link_names collision_spheres collision_sphere_buffer extra_collision_spheres self_collision_ignore self_collision_buffer asset_root_path mesh_link_names lock_joints extra_links cspace urdf_path use_global_cumul grasp_contact_link_names'.split()}
    kin['asset_root_path']=str(robot)
    kin['urdf_path']=str(robot/'X5A.urdf')
    self.names=kin['cspace']['joint_names']
    table={'cuboid':{'table':{'dims':[.94,1.6,.05],'pose':[.53,0,-.025,1.,0.,0.,0.]}}}
    cfg=MotionPlannerCfg.create(robot={'robot_cfg':{'kinematics':kin},'load_dynamics':False},scene_model=table,device_cfg=DeviceCfg(),num_ik_seeds=16,num_trajopt_seeds=4,self_collision_check=True,use_cuda_graph=True,max_batch_size=1,multi_env=False,max_goalset=1)
    cfg.trajopt_solver_config.interpolation_dt=.01
    cfg.graph_planner_config=None
    self.planner=MotionPlanner(cfg)
    self.names=list(self.planner.joint_names)
    print('Transit initialized',self.names,flush=True)
 def plan(self,goal):
    def js(q):
        d={f'joint{j+1}':v for j,v in enumerate([*q,.043,.043])}
        return JointState.from_position(torch.tensor([[d[k] for k in self.names]],device='cuda',dtype=torch.float32),joint_names=self.names)
    result=self.planner.plan_cspace(current_state=js(np.zeros(6)),goal_state=js(goal),max_attempts=2,enable_graph_attempt=0)
    if result is None or not bool(result.success.any()):
        print('planner rejected',goal, getattr(result,'status',None),getattr(result,'valid_query',None),getattr(result,'success',None));return None
    seq=result.get_interpolated_plan()
    names=seq.joint_names or self.names
    q=seq.position.cpu().numpy().reshape(-1,len(names))[:,[names.index('joint'+str(i)) for i in range(1,7)]]
    if not np.all(np.isfinite(q)) or np.max(abs(q[-1]-goal))>.03:
        print('plan offset',q[-1],goal);return None
    return q
if __name__=='__main__':
 import robot
 planner=Transit()
 q=robot.ik(1,[.22,-.17,.17],np.pi/2)
 for _ in range(3):
    t=time.monotonic()
    v=planner.plan(q)
    print('RESULT',time.monotonic()-t,(v.shape,v[0],v[-1],v.min(0),v.max(0)) if v is not None else None)
