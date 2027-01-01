"""Plan bounded batches and publish resumable Surface archives."""

from __future__ import annotations

import json
import sys
import traceback
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from eden.utils.cli.paths import iter_src_files
from eden.utils.cli.retarget import _replace, _with_io_retries


def plan(args, parser):
    """Resolve unique destination paths before loading a model or initializing Genesis."""
    try:
        k, n = map(int, args.shard.split("/"))
        if not 0 <= k < n:
            raise ValueError
    except ValueError:
        parser.error("--shard must be K/N with 0 <= K < N")
    single = args.out.suffix == ".npz" and not args.out.is_dir()
    if (
        single
        and args.skip_existing
        and args.out.is_file()
        and args.src != args.out
        and not args.src.is_dir()
        and not args.supports
        and not args.clip_list
        and n == 1
    ):
        return []
    if args.out.is_file() and not single:
        parser.error("Use a .npz file or an output directory")
    if args.source == "grab" and not args.src.exists():
        parser.error(f"Expected a raw GRAB .npz file or directory at {args.src}")
    if args.source == "grab" and args.src.is_dir() and args.out.resolve().is_relative_to(args.src.resolve()):
        parser.error("Choose a GRAB output outside the recursive input directory")
    if args.source == "omomo":
        clips = (
            [args.src] if (args.src / "human.npz").is_file() else sorted(p.parent for p in args.src.glob("*/human.npz"))
        )
        if not clips:
            parser.error(f"No OMOMO <clip>/human.npz under {args.src}")
        names = [c.name for c in clips]
    else:
        _, root, clips = iter_src_files(args.src, "*.npz" if args.source == "grab" else "*.bvh")
        names = [c.relative_to(root).with_suffix("").as_posix() if args.source == "grab" else c.stem for c in clips]
    repeated = [name for name, count in Counter(names).items() if count > 1]
    if repeated:
        parser.error(f"Duplicate clip names: {repeated[:5]}. Use separate input directories.")
    if single and len(clips) != 1:
        parser.error("Use an output directory for multiple input clips")
    selected = set(names)
    if args.clip_list:
        selected = {line.strip() for line in args.clip_list.read_text().splitlines() if line.strip()}
        if not selected or selected - set(names):
            parser.error(f"Empty --clip-list or unknown clips: {sorted(selected - set(names))[:5]}")
    pairs = [(c, name) for c, name in zip(clips, names, strict=True) if name in selected]
    inputs = {c.resolve() for c in clips}
    jobs = []
    for clip, name in pairs[k::n]:
        out = args.out if single else args.out / Path(name).parent / f"{args.rig}_{Path(name).name}.npz"
        if out.resolve() in inputs or (
            args.source == "omomo" and out.resolve().parent in inputs and out.name in ("human.npz", "object.npz")
        ):
            parser.error(f"Refusing to overwrite input {out}")
        if not (
            args.skip_existing and out.is_file() and (not args.supports or out.with_suffix(".supports.json").is_file())
        ):
            jobs.append((clip, out))
    return jobs


def _load(args, clip, kin):
    from eden.extensions.retargeting.common.sources import (
        load_grab_sequence,
        load_omomo_human,
        load_omomo_sequence,
        load_soma_bvh,
    )

    model = str(args.body_model_path)
    if args.source == "grab":
        stop = None if args.stop is None else 4 * args.stop
        human, objects = load_grab_sequence(
            str(clip), str(args.objects), model, start=4 * args.start, stop=stop, human_only=args.human_only
        )
    else:
        if args.source == "omomo" and args.human_only:
            human, objects = load_omomo_human(str(clip), model), []
        elif args.source == "omomo":
            human, prop = load_omomo_sequence(str(clip), str(args.objects), model)
            prop.poses = prop.poses[args.start : args.stop]
            objects = [prop]
        else:
            human = load_soma_bvh(str(clip), model)
            objects = []
        human = human.slice(args.start, args.stop)
    if not human.num_frames:
        raise ValueError(f"Empty interval for {clip}")
    if args.rig.startswith("wuji_"):
        from eden.extensions.retargeting.surface.wrist import register_wrist

        human = register_wrist(human, kin, args.rig.split("_")[1])
    supports = []
    if args.supports:
        import numpy as np

        from eden.extensions.retargeting.common.sources import SMPLX_HAND_JOINTS
        from eden.extensions.retargeting.common.supports import find_untracked_supports

        hand = np.isin(human.vertex_parts, [human.joint_index(j) for j in SMPLX_HAND_JOINTS])
        supports = find_untracked_supports(objects[0], human.vertices[:, hand])
        objects.extend(s.as_object(human.num_frames) for s in supports)
    return (human, objects), supports


def _publish(result, out, supports):
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as staging:
        tmp = Path(staging) / out.name
        _with_io_retries(lambda: result.save(str(tmp)))
        if supports is not None:
            sidecar = tmp.with_suffix(".supports.json")
            text = json.dumps([s.to_dict() for s in supports], indent=1)
            _with_io_retries(lambda: sidecar.write_text(text))
            _with_io_retries(lambda: _replace(sidecar, out.with_suffix(".supports.json")))
        _with_io_retries(lambda: _replace(tmp, out))
    out.with_suffix(".error.txt").unlink(missing_ok=True)


def run(args, jobs, env, preset, options):
    import torch

    from eden.extensions.retargeting.common.kinematics import RigKinematics
    from eden.extensions.retargeting.surface import SurfacePipeline
    from eden.utils.misc import get_cache_dir

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    kin = RigKinematics(env, list(preset.entities))
    pipe = SurfacePipeline(
        kin, preset, device=device, cache_dir=get_cache_dir("surface", "fields") if args.field_cache else None
    )
    single = args.out.suffix == ".npz" and not args.out.is_dir()
    mode = args.batch_mode or ("mixed" if args.interactions == "v4" and device == "cuda" and not single else "stable")
    failed = []

    def record(out):
        out.parent.mkdir(parents=True, exist_ok=True)
        error = out.with_suffix(".error.txt")
        error.write_text(traceback.format_exc())
        print(f"Failed {out}, see {error}", file=sys.stderr)
        failed.append(out)

    def solve(batch):
        if args.batch_mode is None and single:
            # Keep the established single-clip path independent of bulk retry scheduling.
            from eden.extensions.retargeting.surface import ObjectField, SurfaceMap

            human, objects = batch[0][1]
            mapping = SurfaceMap(kin, preset, human, samples=24, device=device)
            tracks = {}
            for prop in objects:
                grid = ObjectField.from_mesh(
                    prop.mesh, mapping.rig, resolution=40 if prop.name == "table" else 80, cache_dir=pipe.cache_dir
                )
                tracks[prop.name] = (mapping.rig.tensor(prop.poses[None]), grid, prop.fixed)
            meshes = {prop.name: [prop.mesh] for prop in objects}
            return [mapping.retarget([human], tracks, object_meshes=meshes, **options)]
        return pipe.retarget_many([row[1] for row in batch], batch_mode=mode, batch_size=args.batch_size, **options)

    def fit(batch):
        try:
            results = solve(batch)
        except Exception:
            if not args.keep_going:
                raise
            if len(batch) == 1:
                record(batch[0][0])
            else:
                for item in batch:
                    fit([item])
            return
        for (out, (human, _), supports), result in zip(batch, results, strict=True):
            try:
                _publish(result.to_result(kin, human.fps), out, supports if args.supports else None)
            except Exception:
                if not args.keep_going:
                    raise
                record(out)

    for start in range(0, len(jobs), args.batch_size):
        batch = []
        for clip, out in jobs[start : start + args.batch_size]:
            try:
                batch.append((out, *_load(args, clip, kin)))
            except Exception:
                if not args.keep_going:
                    raise
                record(out)
        if batch:
            fit(batch)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(jobs)} Surface clips failed. See .error.txt files.")
