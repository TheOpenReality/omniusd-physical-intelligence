"""RTX readback with bounded buffer waits. Never advance a recorded pose to hide a missing frame."""
import json
import os
from pathlib import Path
import time

import numpy as np
import omni.usd
import paired_camera as cameras
from collect import save, sha


def ready(rgb, masks):
    return (len(rgb) == len(masks) == 3
            and all(isinstance(x, np.ndarray) and x.shape in ((480, 640, 3), (480, 640, 4))
                    and x.dtype == np.uint8 for x in rgb)
            and all(isinstance(m, dict) and np.size(m.get("data")) == 480*640
                    and "idToLabels" in m.get("info", {}) for m in masks))


class Studio(cameras.Studio):
    def setup(self, layout, names, paths):
        super().setup(layout, names, paths)
        from dojo_appearance import configure
        settings = json.loads((Path(os.environ["PI"]) / "named9000/plan.json").read_text())["paired_v2"]
        configure(self, settings.get("appearance"))

    def capture(self, record=True):
        if not record:
            return super().capture(False)
        start = time.monotonic()
        deadline = start + 150.
        before = cameras.dispatcher_time()
        calls = 0
        while time.monotonic() < deadline:
            self.app.update()
            calls += 1
            stamp = cameras.dispatcher_time()
            if (stamp is not None and (before is None or stamp > before)
                    and not omni.usd.get_context().get_stage_loading_status()[2]):
                rgb = [ann.get_data() for ann in self.ann]
                masks = [ann.get_data() for ann in self.seg]
                if ready(rgb, masks):
                    assert not self.timeline.is_playing()
                    self.frame_stamps.append(stamp)
                    if calls > 5:
                        print("CAMERA_READY", calls, time.monotonic()-start, flush=True)
                    return np.stack([x[:, :, :3] for x in rgb])
            if calls in (8, 256) or calls % 2000 == 0:
                print("WAIT_CAMERA", calls, stamp,
                      [np.shape(a.get_data()) for a in self.ann], flush=True)
            if calls > 5:
                time.sleep(.015)
        raise TimeoutError("Missing synchronized camera output at the recorded pose")


def run(app):
    d = Path(os.environ["PI"]) / "named9000"
    expected = os.environ["EXP_PLAN_SHA256"]
    assert sha(d / "plan.json") == expected
    rc = 0
    for i in map(int, os.environ["NAMED_TABLES"].split(",")):
        sid = f"S{i:03d}"
        scene = d / "scenes" / sid
        path = scene / "physics.json"
        if not path.is_file() or (scene / "accepted.json").exists():
            continue
        meta = json.loads(path.read_text())
        where = d / "tries" / meta["run"]
        if (where / "result.json").exists():
            continue
        assert meta["scene"] == sid and meta["outcome"] == "physics_passed"
        assert meta["layout"]["plan_sha256"] == expected
        for letter in "AB":
            for kind in ("raw", "replay"):
                k = f"{letter}_{kind}"
                assert meta["checks"][k]["passed"] and sha(where / (k + ".npz")) == meta["checks"][k]["sha256"]
        meta.update(render_node=os.environ["OMNI_NODE"], render_gpu=os.environ["PICKUP_EVAL_GPU"],
                    render_start=time.time())
        print("RENDER", sid, where.name, flush=True)
        studio = Studio(app, True)
        shared = {}
        reports = meta["video"] = {}
        try:
            for letter in "AB":
                reports[letter] = cameras.video(studio, where, meta, letter, shared)
                if reports[letter]["reasons"]:
                    break
        finally:
            studio.close()
        passed = len(reports) == 2 and not any(item["reasons"] for item in reports.values())
        meta.update(outcome="accepted" if passed else "rejected", elapsed_s=time.time()-meta["time_start"],
                    render_s=time.time()-meta["render_start"])
        save(where / "result.json", meta)
        if passed:
            save(scene / "accepted.json", meta)
            print("PAIR_OK", sid, where.name, flush=True)
        else:
            (scene / f"rejected_{meta['attempt']}").write_text(where.name)
            rc = 2
    return rc
