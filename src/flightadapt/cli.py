"""Command line interface."""

import argparse
import json

from .experiment import run
from .simulate import generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(prog="flightadapt", description="Sim-to-flight telemetry adaptation benchmark")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="create clearly labeled synthetic telemetry")
    gen.add_argument("--out", required=True)
    gen.add_argument("--sim-flights", type=int, default=80)
    gen.add_argument("--real-flights", type=int, default=12)
    gen.add_argument("--seed", type=int, default=7)
    exp = sub.add_parser("run", help="train and compare adaptation strategies")
    exp.add_argument("--data", required=True)
    exp.add_argument("--out", required=True)
    exp.add_argument("--epochs", type=int, default=20)
    exp.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.command == "generate":
        if args.sim_flights < 3 or args.real_flights < 3:
            parser.error("each domain needs at least 3 flight files")
        generate_dataset(args.out, args.sim_flights, args.real_flights, args.seed)
        print(f"Synthetic dataset written to {args.out}; see DATASET_NOTICE.txt")
    else:
        print(json.dumps(run(args.data, args.out, args.epochs, args.seed), indent=2))


if __name__ == "__main__":
    main()
