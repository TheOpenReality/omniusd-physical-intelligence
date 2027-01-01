# Open-RUA on dual X5 arms

The [microwave adapter](../../evaluation/microwave/sim/backend/agent_openrua.py) uses the [Open-RUA SDK 96c72ba9](https://github.com/Open-RUA/uni-robot-agent/tree/96c72ba9dc6f840deac8ff5cba001c91f4100bd2) for session handling, tool binding, serial dispatch, event recording and episode completion. It formats three calibrated RGB views and measured robot state through XPolicyLab's Direct EEF interface. Depth Pro is unused on this path.

The [Cartesian planner](../../evaluation/microwave/sim/backend/cartesian.py) converts flange targets to the SDK's grasp frame and solves intermediate poses using bounded damped least squares. It executes converged waypoints with bounded joint increments. A large reorientation can use a joint-space transit if the final pose converges. Motions share the [timing controls](../../evaluation/microwave/sim/backend/smooth.py) and the episode budget.

Follow the [dependencies and file protocol](../../evaluation/microwave/sim/backend/README.md) and [practice procedure](../../data_generation/microwave/README.md). O01–O03 share one practice conversation. Each evaluation starts in a fresh conversation. Only Open-RUA rehearsal trials receive the frozen Open-RUA memo. The external session submits `move_eef` or `finish`. The SDK's finish event records the agent's claim. The simulator scores the physical trace.
