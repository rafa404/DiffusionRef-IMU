"""Command line entry points for preparation, training and paired evaluation."""

import argparse
from pathlib import Path

import torch

from .evaluation import evaluate
from .external import evaluate_external
from .prepare import build_cache, build_fold
from .training import train


def main():
    parser = argparse.ArgumentParser(prog="python -m diffusionref")
    commands = parser.add_subparsers(dest="command", required=True)
    cache = commands.add_parser("cache", help="Convert the main participant CSVs to memmaps")
    cache.add_argument("--raw", type=Path, required=True)
    cache.add_argument("--cache", type=Path, required=True)
    prep = commands.add_parser("prepare", help="Build a fold and normalization from the cache")
    prep.add_argument("--cache", type=Path, required=True)
    prep.add_argument("--bundle", type=Path, required=True)
    prep.add_argument("--fold", type=int, choices=range(5), required=True)
    prep.add_argument("--protocol", choices=["original", "blind"], required=True)
    prep.add_argument("--map", type=Path)
    for name in ("train", "evaluate", "external"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--cache", type=Path, required=True)
        cmd.add_argument("--bundle", type=Path, required=True)
        cmd.add_argument("--fold", type=int, choices=range(5), required=True)
        cmd.add_argument("--config", type=Path, required=True)
        cmd.add_argument("--guide", type=Path)
        cmd.add_argument(
            "--guide-sha256", help="Required for imported guides without bundle identity"
        )
        cmd.add_argument("--device", default="cpu")
        cmd.add_argument("--threads", type=int, default=1)
        cmd.add_argument("--out", type=Path, required=True)
    t = commands.choices["train"]
    t.add_argument(
        "--stage", choices=["direct", "refiner", "deterministic", "compflow"], required=True
    )
    t.add_argument(
        "--stop-after", type=int, help="Pause at this successful update for a later resume"
    )
    e = commands.choices["evaluate"]
    e.add_argument("--refiner", type=Path, required=True)
    e.add_argument(
        "--refiner-sha256", help="Required for an imported refiner without bundle identity"
    )
    e.add_argument("--batch-size", type=int, default=64)
    e.add_argument("--steps", type=int, nargs="+", default=[4, 8, 16, 32])
    e.add_argument("--noise-draws", type=int, default=0)
    e.add_argument("--shuffle-control", action="store_true")
    e.add_argument("--activity-checkpoint", type=Path)
    e.add_argument("--deterministic", type=Path)
    e.add_argument("--compflow", type=Path)
    ext = commands.choices["external"]
    ext.add_argument("--manifest", type=Path, required=True)
    ext.add_argument("--dataset", choices=["grouvel", "saldana"], required=True)
    ext.add_argument("--scale", choices=["stored", "g-deg-per-second"], required=True)
    ext.add_argument(
        "--external-config", type=Path, default=Path("configs/external_diagnostic.json")
    )
    ext.add_argument("--refiner", type=Path, required=True)
    ext.add_argument("--refiner-sha256")
    ext.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.command == "cache":
        build_cache(args.raw, args.cache)
    elif args.command == "prepare":
        build_fold(args.cache, args.bundle, args.fold, args.protocol, args.map)
    else:
        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)
        if args.command == "train":
            train(args)
        elif args.command == "evaluate":
            evaluate(args)
        else:
            evaluate_external(args)
