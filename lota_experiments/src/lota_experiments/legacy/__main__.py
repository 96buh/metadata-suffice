import argparse
import os
from importlib import import_module
from pathlib import Path

from .adaptation import MODELS, adapt
from .deployment import deploy


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("adapt")
    training.add_argument("--task", choices=MODELS, required=True)
    training.add_argument("--method", choices=("base", "lota", "mu", "scale"), required=True)
    training.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    training.add_argument("--out", type=Path, required=True)
    deployment = commands.add_parser("deploy")
    deployment.add_argument("--allocation", choices=("mu", "damage", "marginal"), required=True)
    deployment.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(os.environ["LOTA_ROOT"]).resolve()
    common = import_module("common")
    if Path(common.ROOT).resolve() != root:
        parser.error("Prepare the pinned LoTA-QAF checkout and source its environment first.")
    if (
        args.command == "adapt"
        and args.method == "lota"
        and "--final_model_only" not in (root / "scripts/exp/exp_train.py").read_text()
    ):
        parser.error("Apply the LoTA seed patch before running this baseline.")
    import_module("lota_launch").register_qwen3()
    common.patch_inductor_woq()
    out = args.out.resolve()
    out.mkdir(parents=True)
    if args.command == "adapt":
        adapt(root, out, args.task, args.method, args.seed)
    else:
        deploy(root, out, args.allocation)


if __name__ == "__main__":
    main()
