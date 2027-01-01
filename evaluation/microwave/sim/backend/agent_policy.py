"""Dual X5 control for autonomous microwave practice and evaluation.

An external session chooses one action at a time. The simulator supplies only
calibrated views and measured robot state, executes commands and scores the run.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import motion
import robot
from backend.cartesian import plan_open
from backend.observations import eef, rua, snapshot
from backend.smooth import TimedMotion, just_path
from XPolicyLab.policy.JustRUA.observations.observer import Observer
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.policy import EefAgentPolicy
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.policy import MotionOutcome, RoboDojoActionSpec
from XPolicyLab.policy.JustRUA.observations.depth import GUIDE
from XPolicyLab.policy.JustRUA.policy import JustRUAPolicy, CONTROL_CAP
from uni_robot_agent.tools.episode import tool_specs

HZ, STEPS, TURNS = 30, 1800, 60
SLIDE = .044
LIMIT = np.array([10.] * 5 + [3.14])
TASK = ('Open the microwave, grasp and lift the sweet potato, place it stably in the center '
        'inside the oven and release it. Withdraw the hand, close the door, set the timer and '
        'start the microwave. If there is a separate start button, press it after setting the timer.')
DOCS = ('Two X5 arms in simulation. Tabletop z=0, +z up. Gripper 0 closed to 1 open '
        '(one finger slides 0 to 44 mm). The commanded XYZ is the midpoint of the gripping faces, '
        '150.1 mm along link6 local +X. Local ±Y is the closing axis. Finger tips extend 7.5 mm '
        'further along +X. The two measured slide positions are in mm. Camera K is in pixels. '
        'T_world_from_optical maps camera coordinates (+X right, +Y down, +Z forward) to world metres. '
        'No collision planner. Control rate 30 Hz. Use one tool call per turn. Call finish with '
        'status success when done or give_up to stop trying. No task score is available.')
STATUSES = ('success', 'give_up')


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def action_spec():
    labels = tuple(f'{arm}_{key}' for arm in eef.ARMS for key in
                   [*(f'joint{i}' for i in range(1, 7)), 'gripper'])
    return RoboDojoActionSpec(labels, np.tile(np.r_[-LIMIT, 0.], 2), np.tile(np.r_[LIMIT, 1.], 2),
                              HZ, DOCS, tuple([.05] * 6 + [.2]) * 2)


@contextmanager
def tabletop(bases):
    # Upstream bounds are module constants for RoboDojo's z=.765 table.
    # Each simulation worker runs one episode at a time. Restore on exit.
    saved = eef.ARM_BASE_ORIGIN, eef.TABLE_SURFACE_Z, eef._MIN_GRASP_Z
    eef.ARM_BASE_ORIGIN = dict(zip(eef.ARMS, bases))
    eef.TABLE_SURFACE_Z, eef._MIN_GRASP_Z = 0., -.065
    try:
        yield
    finally:
        eef.ARM_BASE_ORIGIN, eef.TABLE_SURFACE_Z, eef._MIN_GRASP_Z = saved


class Episode:
    def __init__(self, observe, act, out, client):
        self.observe, self.act, self.client = observe, act, client
        self.out = Path(out)
        self.instruction = TASK + ('\n' + client.autonomous if client.autonomous else '')
        self.out.mkdir(exist_ok=True, parents=True)
        self.actions = self.decisions = 0
        self.status = 'limit'
        self.capture()
        self.ik = rua.ArmFK(robot.URDF, [f'joint{i}' for i in range(1, 7)],
                            tip=rua.GRASP_SITE, extension=rua.GRASP_SITE_URDF)

    def capture(self):
        raw = self.observe()
        self.bases = np.asarray(raw['bases'], float)
        self.obs = snapshot(raw, STEPS - self.actions, TASK, HZ, SLIDE)

    def start(self, policy):
        policy.prepare(self.obs)
        policy._messages[-1]['content'] = 'Goal: ' + self.instruction

    def record(self, name):
        files = ['agent_policy.py', 'agent_openrua.py', 'observations.py']
        hashes = {f: sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in files}
        just = name == 'justrua'
        config = dict(framework=name, adapted=True, instruction=self.instruction,
                      source_sha256=hashes, transport=self.client.transport, native_coding=False,
                      planner='X5 local IK' if just else 'Open-RUA bounded DLS',
                      depth='DepthPro-hf' if just else None, gripper_full_slide_m=SLIDE,
                      control_hz=HZ, max_actions=STEPS, max_decisions=TURNS,
                      max_controls_per_motion=CONTROL_CAP if just else None,
                      joint_step_rad=.05, bases=self.bases.tolist())
        write(self.out/'agent_config.json', config)

    def execute(self, chunk):
        for action in chunk.actions:
            if self.actions >= STEPS:
                break
            q = []
            for arm in eef.ARMS:
                joints = action.data[arm + '_arm_joint_state']
                slide = SLIDE * float(action.data[arm + '_ee_joint_state'][0])
                q.append(np.r_[joints, slide, slide])
            self.act(np.stack(q))
            self.actions += 1

    def just_plan(self, *, arm, target_pose):
        i = eef.ARMS.index(arm)
        current = self.obs.state[arm + '_arm_joint_state']
        rotation = Rotation.from_quat(target_pose[[4, 5, 6, 3]])
        tip = target_pose[:3] + rotation.apply(robot.TIP)
        # motion.target expects the rig's original base translation and raw tip.
        tip += motion.BASES[i] - self.bases[i]
        target = np.r_[tip, rotation.as_euler('ZYX', degrees=True), 0.]
        try:
            end = motion.target(i, target, current)[:6]
        except ValueError:
            return dict(status='X5 IK unreachable')
        return just_path(i, current, end, tip, rotation)

    def open_plan(self, *, arm, target_pose):
        return plan_open(self, arm=arm, target_pose=target_pose)


class OpenController(TimedMotion, EefAgentPolicy):
    """EEF front end for the SDK tool handler."""


class JustController(TimedMotion, JustRUAPolicy):
    def _system_message(self):
        return (f'Control two X5 arms with three RGB views and predicted depth. {TURNS} decisions total. '
                f'Only the first {CONTROL_CAP} control steps of each move execute. Any remaining suffix '
                'is discarded. Check measured state and arrival error after each move.\n' + GUIDE + '\n' + DOCS)

    def _observation_message(self, observation):
        msg = super()._observation_message(observation)
        msg['content'][0]['text'] += f'\nDecisions remaining: {TURNS - self.calls}'
        return msg

    def _build_tools(self, spec):
        move = super()._build_tools(spec)[0]
        stop, = tool_specs(STATUSES)
        return [move, dict(type='function', function=dict(name=stop.name, description=stop.description,
                                                          parameters=stop.input_schema))]

    def _is_motion_tool(self, name):
        return name == 'finish' or super()._is_motion_tool(name)

    def _handle_motion(self, name, arguments, observation):
        if name != 'finish':
            return super()._handle_motion(name, arguments, observation)
        if arguments.get('status') not in STATUSES:
            return self._repair('finish requires status success or give_up')
        reason = 'done' if arguments['status'] == 'success' else 'give_up'
        return MotionOutcome(self._stop_chunk(reason, arguments, observation), 'Episode ended.')


def run_just(ep):
    observer = Observer(None)
    try:
        policy = JustController(action_spec=action_spec(), planner=ep.just_plan, observer=observer, client=ep.client)
        policy._max_llm_calls = TURNS
        ep.start(policy)
        while policy.calls < TURNS and ep.actions < STEPS:
            try:
                chunk = policy.act(ep.obs)
            finally:
                ep.decisions = policy.calls
                write(ep.out/'agent_turns.json', policy.transcript() or [])
            meta = chunk.actions[0].meta
            if meta.get('request_stop'):
                if meta.get('stop_detail') != 'LLM call budget exhausted':
                    ep.status = 'finish' if meta['stop_reason'] == 'done' else 'give_up'
                break
            start = ep.actions
            ep.execute(chunk)
            policy.confirm_executed(ep.actions - start)
            if policy.calls < TURNS and ep.actions < STEPS:
                ep.capture()
    finally:
        observer.close()


def run_agent(framework, observe, act, references, out, client):
    name = framework.lower().replace('-', '').replace('_', '')
    if name not in ('justrua', 'openrua'):
        raise ValueError(framework)
    if references:
        raise ValueError('Autonomous episodes cannot take reference trajectories')
    if client.trial.endswith('-rehearsal'):
        if not client.autonomous.strip():
            raise ValueError('Rehearsal requires a frozen practice memo')
    elif client.autonomous:
        raise ValueError('Only rehearsal may receive a practice memo')
    ep = Episode(observe, act, out, client)
    ep.record(name)
    with tabletop(ep.bases):
        if name == 'justrua':
            run_just(ep)
        else:
            from backend.agent_openrua import run_open
            run_open(ep)
    return dict(status=ep.status, decisions=ep.decisions, actions=ep.actions)
