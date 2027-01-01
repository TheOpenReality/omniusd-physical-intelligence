# Microwave policy sessions

The [simulator](../experiment.py) supplies live RGB frames, camera calibration and measured dual X5 readings. [JustRUA](../../../../agents/justrua/README.md) adds predicted depth. [Open-RUA](../../../../agents/openrua/README.md) uses its SDK's serial tool executor. Both wait for **one action from a separate session** per turn. The file bridge runs locally with Python 3.11, needs no API key and makes no model requests. Arrange the decision maker separately. Any service costs and model settings are the operator's responsibility.

## Simulator dependencies

Follow the [simulation setup](../../../../docs/SETUP.md) and [microwave run instructions](../../README.md). The [launcher](../../run.sh) uses these external inputs under `$THEOMNIUSD_WORKDIR`. Keep the upstream checkouts intact.

| Default path | Environment variable | Input |
|---|---|---|
| `RoboDojo/XPolicyLab` | `ROBODOJO_ROOT` points to the parent | [XPolicyLab e17e8b09](https://github.com/XPolicyLab/XPolicyLab/tree/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e) with the Direct EEF policy and its declared dependencies |
| `JustRUA` | `JUSTRUA_ROOT` | [JustRUA 3a23247c](https://github.com/ZefanW/JustRUA/tree/3a23247c8301cbc1042b5c9427967e8fc15a82e6) containing `policy/JustRUA` |
| `uni-robot-agent` | `OPEN_RUA_ROOT` | [Open-RUA 96c72ba9](https://github.com/Open-RUA/uni-robot-agent/tree/96c72ba9dc6f840deac8ff5cba001c91f4100bd2) containing `uni_robot_agent` |
| `DepthPro-hf` | `JUSTRUA_DEPTHPRO_CHECKPOINT` | [Apple Depth Pro de816c8c](https://huggingface.co/apple/DepthPro-hf/tree/de816c8ce7168afcb231f96d501d72b869d0beda) with `config.json`, `preprocessor_config.json` and `model.safetensors` |
| `policy_deps` | `RUA_POLICY_DEPS` | Optional Python dependency directory with priority over simulator site-packages |

Both adapters import the two policy checkouts. The simulator interpreter needs the SDK's native runtime dependencies and the `robodojo` and `xpolicylab` extras from its `pyproject.toml`. The native exclusions are `openai-codex`, `claude-agent-sdk` and `textual`. The reference setup used `websockets==15.0.1`. JustRUA additionally loads the local Depth Pro weights using `transformers==4.57.6`, PyTorch, torchvision and safetensors. The upstream loader checks the three files against its pinned hashes.

To check imports without launching Isaac Sim, run at the repository root after setting `THEOMNIUSD_WORKDIR` and the overrides above as needed.

```bash
(
  source common/env.sh
  omni_sim_paths
  export JUSTRUA_ROOT="${JUSTRUA_ROOT:-$BASE/JustRUA}"
  export PYTHONPATH="$OMNI_REPO/evaluation/microwave/sim:${OPEN_RUA_ROOT:-$BASE/uni-robot-agent}:${RUA_POLICY_DEPS:-$BASE/policy_deps}:$PYTHONPATH"
  "$SIMPY" -B -c 'import backend.agent_policy, backend.agent_openrua'
)
```

This reads the X5 URDF. It leaves depth inference, rendering and simulator startup untested. The live launcher adds the policy dependency overlay after Kit initialization. Keep any binary modules in the overlay compatible with the simulator’s Python version.

## Blind operator loop

The coordinator starts one channel with `bash evaluation/microwave/run.sh J01` after [initializing the run](../../../../data_generation/microwave/README.md). Set `RUA_MODEL` and `RUA_EFFORT` to the actual external session settings. The launcher records those labels and cannot verify the provider's runtime.

In a second shell at the repository root, set `RUA_WORK` to the same initialized run directory and bind the operator to the assigned channel. The CLI itself needs only the Python standard library.

```bash
export RUA_CHANNEL=J01
turn=evaluation/microwave/sim/backend/turn.py
python3 -B "$turn" "$RUA_CHANNEL" 1
```

The returned JSON contains `turn`, `prompt` and an ordered list of `images`. Display the full prompt and the images in that order. Image names are relative to `$RUA_WORK/channels/J01/inbox/001/` for this first turn. For an isolated process, add `--inline-images` to every invocation to replace names with PNG or JPEG data URIs. Present only this packet to the decision maker. The first prompt includes the tool definitions. Later prompts supply incremental feedback and observations, sometimes only a correction with no images.

Send exactly one model-selected JSON action for the current turn, using **one** of the following forms. The command waits for the next packet.

```bash
python3 -B "$turn" "$RUA_CHANNEL" 1 --action - < reply.json
python3 -B "$turn" "$RUA_CHANNEL" 1 --action reply.json
python3 -B "$turn" "$RUA_CHANNEL" 1 "$reply_json"
```

If the response is `{"waiting_for":2}`, poll with `python3 -B "$turn" "$RUA_CHANNEL" 2` and no action. The CLI waits 90 seconds by default. Use `--wait 0` for immediate polling. The simulator times out after one hour per decision. Stop on `{"closed":true,"decisions":2}` with the actual decision count. Reusing an inbox or overwriting an accepted submission fails.

### Message examples

These illustrate the wire format. Keep examples and coordinator instructions out of the blind policy's observations.

```json
{"name":"move_eef","arguments":{"targets":{"right_gripper":0.6,"jaw_steps":8,"hold_steps":3},"note":"Open the right jaw gradually."}}
```

```json
{"name":"finish","arguments":{"status":"give_up","summary":"I could not complete the task."}}
```

Each `targets` key starts with `left_` or `right_` followed by `x`, `y`, `z` in metres, `pitch_deg`, `roll_deg`, `yaw_deg` in degrees or `gripper` in [0, 1]. Use absolute world-frame grasp positions. Zero angles point straight down. Follow the current tool definitions for bounds and rotations. Both arms can move together. Optional integer `move_steps`, `jaw_steps` and `hold_steps` go directly inside `targets`, each from 0 to 120. Arm movement precedes jaw adjustment and dwell. All phases count toward the 1,800 controls at 30 Hz. Each episode allows at most 60 decisions. A `finish` status of `success` or `give_up` is a self-report. The physics grader determines task success independently.

## Session boundaries and evidence

Use one practice session for J01–J03 and a separate one for O01–O03. After each practice episode relay only the automatic `success`, `events_s` and `failures` fields to that framework's session. Each session authors its own memo after its third episode. Use one fresh session per A01–A36 trial. Share no history, scores, simulator files or other channels. The rehearsal condition appends only its framework's frozen memo. Direct and practice reject injected memos.

The CLI separates files by channel. It provides no OS-level sandbox. Run it on the coordinator side and relay packets and replies when the decision maker must have no filesystem access. Keep trial directories, the schedule, logs and source code private from the decision maker. The coordinator can audit `channels/<channel>/inbox/<turn>/request.json` and `action.json`, plus `<trial>/codex_actions.jsonl`, `<trial>/policy/agent_config.json` and `<trial>/policy/agent_turns.json`. The legacy action log name identifies the file format. Check `run.json` for the declared session model and transport.
