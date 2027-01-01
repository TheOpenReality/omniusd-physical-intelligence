"""Score and collision-screen distinct local grasp anchors at fixed scene poses."""
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import numpy as np


def unique_candidates(entries):
    """Treat 180° flips as one grasp. plan.generate solves both wrist orientations."""
    used = set()
    for entry in entries:
        c = entry["candidate"]
        key = (*np.rint(np.array(c["local"]) * 1000).astype(int),
               round(math.degrees(c["yaw"])) % 180, round(c["width"] * 1000))
        if key not in used:
            used.add(key)
            yield entry


def rank(layouts, poses, episode, report):
    name = episode["asset_id"]
    arm = int(episode["arm_plan"] == "right")
    here = next(p for p in poses if p["name"] == name)
    others = [(np.array(p["center"]), layouts.rot(p["angle"]), np.array(p["dims"][:2])/2)
              for p in poses if p["name"] != name]
    entries = layouts.bank[name][str(arm)]
    report.update(bank_size=len(entries), candidates=[])
    feasible = []
    for entry in unique_candidates(entries):
        c = entry["candidate"]
        check = dict(reference=entry["ref"], action_seed=entry["seed"])
        report["candidates"].append(check)
        pos = here["xy"] + layouts.rot(here["angle"]) @ np.array(c["local"][:2])
        handle = pos, layouts.rot(here["angle"] + c["yaw"]), np.array([.061, .026])
        margin = min(layouts.sep(handle, obj) for obj in others)
        check["gap_mm"] = round(1000*margin, 3)
        if margin < .009:
            check["status"] = "obstacle"
            continue
        try:
            _, action, _ = layouts.generate(layouts.CAT[name], c, arm, here["xy"],
                                             here["angle"], None, entry["seed"])
        except (ValueError, np.linalg.LinAlgError) as exc:
            check["status"] = str(exc)
            continue
        wrist = float(np.abs(action[:, arm*7 + 5]).max())
        if wrist > 1.63:
            check["status"] = "wrist_limit"
            continue
        # Prefer flat, centered, unobstructed approaches with less wrist travel.
        # Distances are scaled in centimetres. Do not use test results or latent scene labels.
        offset = np.linalg.norm(pos - here["center"])
        cost = float(offset/.03 + wrist/1.63 - min(margin, .06)/.06)
        check.update(status="ik_feasible", cost=cost)
        feasible.append((cost, entry, check))
    return sorted(feasible, key=lambda item: (item[0], item[1]["ref"]))


class Planner:
    planner = None

    def solve(self, lib, poses, episode, report):
        name = episode["asset_id"]
        hand = int(episode["arm_plan"] == "right")
        opts = rank(lib, poses, episode, report)
        if not opts:
            raise ValueError("no_ik")
        pose = next(p for p in poses if p["name"] == name)
        world = lib.world(poses, hand)
        if self.planner is None:
            self.planner = lib.Transit(world)
        else:
            self.planner.planner.update_world(lib.Scene.create(world))
        solved = []
        for cost, anchor, check in opts:
            try:
                info, action, phase = lib.generate(lib.CAT[name], anchor["candidate"], hand,
                    pose["xy"], pose["angle"], self.planner, anchor["seed"])
            except (ValueError, np.linalg.LinAlgError) as exc:
                check["status"] = "motion_" + str(exc)
                continue
            assert info["transit"] == "cuRobo"
            info.update(episode=episode["episode"], reference=anchor["ref"],
                        prompt=episode["prompt_draft"], awake=True)
            check["status"] = "planned"
            solved.append((cost, info, action, phase))
            if len(solved) == 2:
                break
        if not solved:
            raise ValueError("no_transit")
        return solved

    def propose(self, lib, i, start):
        scene = lib.plan["scenes"][i - 1]
        sid = scene["scene"]
        folder = lib.D / "scenes" / sid
        folder.mkdir(exist_ok=True)
        done = folder / f"planned_{start}"
        if done.exists() or (folder / "accepted.json").exists():
            return
        pair = lib.plan["episodes"][2*i - 2:2*i]
        attempts = []
        made = 0
        accepted_layouts = 0
        for j in range(80):
            key = [scene["sequence_seed"], start, j]
            rng = np.random.default_rng(key)
            record = dict(layout_seed=key, grasps={}, plans=[])
            attempts.append(record)
            try:
                poses, _, extras = lib.layout(scene, pair, start + j, rng)
                lighting = int(rng.integers(2**30))
                candidates = [self.solve(lib, poses, e, record["grasps"].setdefault(e["order"], {}))
                              for e in pair]
            except (ValueError, np.linalg.LinAlgError) as exc:
                record["reject"] = str(exc)
                continue
            # Alternative grasps share the exact object poses, initial state and lighting.
            # The old solver consumes at most ten plans per wave.
            combos = sorted(itertools.product(*candidates), key=lambda ab: sum(c[0] for c in ab))
            for rank_index, ab in enumerate(combos):
                t = start + made
                path = lib.D / "plans" / f"{sid}_{t:03d}.npz"
                results = {}
                for letter, (_, info, action, phase) in zip("AB", ab, strict=True):
                    results.update({letter+"info": json.dumps(info), letter+"action": action,
                                    letter+"phase": phase})
                layout = dict(scene=sid, attempt=t, poses=poses, extra_IK=extras, seed=lighting,
                              restarts=j, plan_sha256=lib.digest)
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, layout=json.dumps(layout), **results)
                tmp.replace(path)
                record["plans"].append(dict(attempt=t, rank=rank_index, lighting_seed=lighting,
                    anchors=[c[1]["reference"] for c in ab], sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                made += 1
                if made == 10:
                    break
            accepted_layouts += 1
            if made == 10 or accepted_layouts >= 4:
                break
        log = lib.D / "candidates" / f"{sid}_{start}.json"
        tmp = log.with_suffix(".part")
        tmp.write_text(json.dumps(dict(plan_sha256=lib.digest, scene=sid, trials=attempts),
                                  indent=2, allow_nan=False))
        tmp.replace(log)
        done.write_text("done")
        print(sid, made, "plans", accepted_layouts, "layouts",
              Counter(e.get("reject", "ready") for e in attempts), flush=True)


if __name__ == "__main__":
    import layouts
    planner = Planner()
    for scene_id in map(int, os.environ["NAMED_TABLES"].split(",")):
        planner.propose(layouts, scene_id, int(os.environ["EXP_ATTEMPT"]))
