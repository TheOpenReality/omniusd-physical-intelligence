# JustRUA on dual X5 arms

The [microwave adapter](../../evaluation/microwave/sim/backend/agent_policy.py) uses [JustRUA 3a23247c](https://github.com/ZefanW/JustRUA/tree/3a23247c8301cbc1042b5c9427967e8fc15a82e6) for observation enrichment, `act()` and execution feedback. The agent sees head and wrist RGBs, estimated depth from the local Apple Depth Pro checkpoint, measured arm and finger state and camera calibration. Depth is predicted from RGB and may be unavailable for a view.

[Local X5 inverse kinematics](../../evaluation/microwave/sim/motion.py) and [timed interpolation](../../evaluation/microwave/sim/backend/smooth.py) produce a command sequence. Only its first 20 controls execute. The adapter confirms the played count and discards the suffix, including any unexecuted jaw command. The next observation allows replanning.

Follow the [dependencies and file protocol](../../evaluation/microwave/sim/backend/README.md) and [practice procedure](../../data_generation/microwave/README.md). J01–J03 share one practice conversation. Each evaluation starts in a fresh conversation. Only JustRUA rehearsal trials receive the frozen JustRUA memo. The external session submits `move_eef` or `finish`. This adaptation uses no native coding client or CuRobo planner.
