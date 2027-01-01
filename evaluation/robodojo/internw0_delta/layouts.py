"""Stage measured or caller-selected scenes in an isolated RoboDojo working tree."""
import hashlib
import json
import re
from pathlib import Path

from records import PHASES, PROTOCOL, TASK, check_files, paired, read_archive, save_json, sha, stage

LAYOUTS = Path("Assets/Eval_Layout/RoboDojo/arx_x5")


def scene_dependencies(data):
    scene = json.loads(data)
    yield Path("Background") / scene["Background"]["category_name"]
    yield Path("Room") / scene["Room"]["default"]
    for material in re.findall(r"material_[0-9]{4}", data.decode()):
        yield Path("Material") / material
    for category, items in scene["Rigid"].items():
        group = "Rigid" if category == "bowl" else "Clutter"
        for obj in items:
            folder = Path("Object/RoboDojo") / group / category / f"{obj['category_idx']:05d}"
            yield folder / "object.usdz"
            yield folder / "metadata.json"


def archived_scenes(archive, phase, version):
    seed, n, _, root, batch = PHASES[phase]
    prefix = f"{root}/layout/{'main' if phase == 'main' else batch}"
    with read_archive(archive) as z:
        lock = json.loads(z.read(f"{prefix}/lock.json"))
        if (lock["task"], lock["asset_version"], lock["seed"], lock["primary"], lock["official"]) != (
                TASK, version, seed, list(range(n)), False):
            raise ValueError("Unexpected asset version or scene lock")
        expected = {r["layout_id"]: r for r in lock["layouts"]}
        for i, row in enumerate(paired(z, phase)):
            name = str(LAYOUTS / str(seed) / f"{TASK}_{i}.json")
            data = z.read(f"{prefix}/{name}")
            digest = hashlib.sha256(data).hexdigest()
            if (expected[i]["path"], expected[i]["sha256"], row["layout_sha256"]) != (name, digest, digest):
                raise ValueError(f"Scene identity mismatch at {i}")
            yield data


def prepare(args):
    cfg = stage(args.phase)
    seed = cfg["seed"]
    check_files({args.dojo / k: v for k, v in PROTOCOL["simulator"].items()})
    assets = args.dojo / "Assets"
    version = json.loads((assets / "ASSET_VERSION.json").read_text())["version"]
    root = args.out / "dojo"
    args.out.mkdir(parents=True)
    folder = root / LAYOUTS / str(seed)
    folder.mkdir(parents=True)
    # RoboDojo resolves assets relative to env/.., so env itself must be a directory.
    (root / "env").mkdir()
    for child in (args.dojo / "env").iterdir():
        if child.name != "__pycache__":
            (root / "env" / child.name).symlink_to(child)
    for tree in ("src", "task", "env_cfg", "utils", "XPolicyLab", "third_party", "scripts"):
        (root / tree).symlink_to(args.dojo / tree)
    for name in ("Object", "Room", "Material", "Robots", "Background", "ASSET_VERSION.json"):
        (root / "Assets" / name).symlink_to((assets / name).resolve(strict=True))

    if args.archive:
        scenes = archived_scenes(args.archive, args.phase, version)
    else:
        scenes = ((args.layouts / f"{TASK}_{i}.json").read_bytes() for i in cfg["primary"])
    dependencies = set()
    digests = []
    for i, data in zip(cfg["primary"], scenes, strict=True):
        dependencies.update(scene_dependencies(data))
        path = folder / f"{TASK}_{i}.json"
        path.write_bytes(data)
        digests.append(sha(path))
    missing = [p for p in dependencies if not (assets / p).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} RoboDojo asset references, including {missing[0]}")
    report = dict(source="archive" if args.archive else "local", asset_version=version, seed=seed,
                  phase=args.phase, layouts=digests, asset_references=len(dependencies))
    save_json(args.out / "layout_check.json", report)
    print(f"Prepared {len(digests)} {report['source']} layouts, {len(dependencies)} asset references")
