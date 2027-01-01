"""Launch only the pinned General Pickup simulator. Keep its native task and scoring."""
import hashlib
import json
import os
import sys
from pathlib import Path

CHECKS = {
    "src/eval_client/main.py": "23a5580488c1286865b458108ec97fc917732993da8bbbf4b213c0e8acd5a733",
    "src/eval_client/eval_env.py": "d60eb3529d0417879e01147832e02d5252a63c57f8177317b8d80976c490f3af",
    "task/RoboDojo/tasks/general_pickup.py": "05af8636e8975abc235ceafe57a8f7048a69f7da32f810ca985586d560586bc5",
    "env/reward_manager/func_parser.py": "6bc6f99c067b1ecab668071937745e0ef7b76be0afcb1ba4ee50f25ca3ab510e",
    "env/reward_manager/reward_manager.py": "ab7376b905bef9f9a9b556b22f9081827a7480d8eb21ad4597a358912007f6ba",
}


def verify(suite):
    for filename, digest in CHECKS.items():
        if hashlib.sha256((suite / filename).read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected RoboDojo revision for " + filename)


def main():
    verify(Path.cwd())
    from isaaclab.app import AppLauncher

    register = AppLauncher.add_app_launcher_args

    def exact_options(parser):
        # The initial pass can otherwise interpret --device as --device_id.
        parser.allow_abbrev = False
        register(parser)

    AppLauncher.add_app_launcher_args = staticmethod(exact_options)
    try:
        from src.eval_client import main as client
    finally:
        AppLauncher.add_app_launcher_args = staticmethod(register)
    import carb

    if carb.settings.get_settings().get("/renderer/activeGpu") != client.args_cli.device_id:
        raise RuntimeError("Unexpected renderer GPU selection")
    create = client.create_eval_env

    def no_video(*args, **kwargs):
        env = create(*args, **kwargs)
        if (env.task_name, env.step_lim, env.eval_batch, env.num_envs,
            int(env.eval_seed), int(os.environ["EVAL_NUM"])) != (
                "general_pickup", 200, True, 10, client.args_cli.seed, 50):
            raise ValueError("Unexpected General Pickup configuration")
        reset = env.reset

        def traced_reset(*a, **kw):
            result = reset(*a, **kw)
            actual = {int(i): int(n) for i, n in env.current_env_seed_map.items()}
            print("LAYOUT_BATCH", json.dumps(actual), flush=True)
            return result

        env.reset = traced_reset
        # Disable the optional recording stream only. Live camera observations remain enabled.
        env._stream_vision = lambda env_idx, frame: None
        return env

    client.create_eval_env = no_video
    client.main()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        verify(Path(sys.argv[2]))
        print(f"Verified {len(CHECKS)} RoboDojo client and scoring source digests")
    else:
        main()
