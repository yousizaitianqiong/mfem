"""在同一台机器按 AB、BA 顺序运行 matched 对照，保留每次原始输出。"""

import argparse
import hashlib
import json
import math
import shlex
import statistics
import subprocess
from pathlib import Path


def rows(output, tag):
    return [dict(word.split("=", 1) for word in shlex.split(line)[1:])
            for line in output.splitlines() if line.startswith(tag + " ")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master", type=Path)
    parser.add_argument("other", type=Path)
    parser.add_argument("backend", choices=("cuda", "hip", "cpu"))
    parser.add_argument("D", type=int)
    parser.add_argument("Q", type=int)
    parser.add_argument("N", type=int)
    parser.add_argument("warmup", type=int)
    parser.add_argument("calls", type=int)
    parser.add_argument("samples", type=int)
    parser.add_argument("--pins", nargs=2, required=True, metavar=("MASTER", "OTHER"),
                        help="MFEM Git commit (40 hex) or static executable SHA-256 (64 hex)")
    args = parser.parse_args()
    gpu = args.backend != "cpu"
    if gpu and args.pins[0] == args.pins[1]:
        parser.error("GPU comparison requires two distinct pins")
    programs = [p.resolve(strict=True) for p in (args.master, args.other)]
    for program, pin in zip(programs, args.pins):
        if len(pin) not in (40, 64) or any(c not in "0123456789abcdef" for c in pin):
            parser.error("expected a full commit ID or executable SHA-256")
        if len(pin) == 64:
            digest = hashlib.sha256()
            with program.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(chunk)
            if pin != digest.hexdigest():
                parser.error(f"executable SHA-256 mismatch for {program}")
    sizes = (args.D, args.Q, args.N, args.warmup, args.calls, args.samples)
    common = ["time", args.backend, "matched", *map(str, sizes)]
    requested = dict(kind="gpu" if gpu else "cpu_smoke", mode="time", basis="matched",
                     backend=args.backend, D=str(args.D), Q=str(args.Q), precision="double",
                     seed="5702", warmup=str(args.warmup), calls=str(args.calls), samples=str(args.samples))
    signature = None
    ratios = []
    for block, order in enumerate(((0, 1), (1, 0)), start=1):
        medians = {}
        for side in order:
            pin = args.pins[side]
            cmd = [str(programs[side]), *common]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    universal_newlines=True)
            print(json.dumps(dict(block=block, arm=("master", "other")[side], pin=pin, argv=cmd,
                                  exit=result.returncode, stdout=result.stdout, stderr=result.stderr)),
                  flush=True)
            if result.returncode:
                return result.returncode
            case, = rows(result.stdout, "CASE")
            git = case.pop("mfem_git")
            if len(pin) == 40 and git != pin and not git.endswith("-g" + pin):
                raise ValueError(f"linked MFEM revision differs from requested revision: {git}")
            if any(case.get(k) != v for k, v in requested.items()):
                raise ValueError("run parameters differ from request")
            device = rows(result.stdout, "GPU")
            shapes = rows(result.stdout, "SHAPE")
            if len(device) != int(gpu) or len(shapes) != 2 or int(shapes[1]["n"]) != args.N:
                raise ValueError("device or mesh evidence missing")
            if gpu:
                memory = dict(trial_E="device", test_E="device")
                if not device[0]["uuid"].strip("0") or rows(result.stdout, "MEMORY") != [memory, memory]:
                    raise ValueError("missing device identity or E-vector residency")
            current = case, device, shapes
            if signature is not None and signature != current:
                raise ValueError("device, shape or run parameters changed between arms")
            signature = current
            for tag in ("FA_CHECK", "REPEAT_CHECK"):
                check, = rows(result.stdout, tag)
                if check["status"] != "PASS":
                    raise ValueError(f"{tag} failed")
            samples = rows(result.stdout, "SAMPLE")
            if [int(s["index"]) for s in samples] != list(range(args.samples)):
                raise ValueError("incomplete sample sequence")
            times = [int(s["batch_ns"]) / args.calls for s in samples]
            if not all(t > 0 and math.isfinite(t) for t in times):
                raise ValueError("invalid batch duration")
            medians[side] = statistics.median(times)
        ratios.append(medians[1] / medians[0])
    if gpu:
        print(json.dumps(dict(matched_other_over_master_by_block=ratios,
                              median_paired_ratio=statistics.median(ratios))))
    else:
        print(json.dumps(dict(kind="cpu_smoke", completed_blocks=len(ratios))))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
