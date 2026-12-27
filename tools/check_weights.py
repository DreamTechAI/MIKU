"""Check the local checkpoint layout without importing torch or allocating a GPU."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from miku_config import MikuConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Check another inference configuration, e.g. cfgs/miku.yaml for Base")
    parser.add_argument("--weights-dir")
    pbr = parser.add_mutually_exclusive_group()
    pbr.add_argument("--albedo-only", action="store_true")
    pbr.add_argument("--pbr-turbo", action="store_true", help="Check one-step PBR Turbo weights")
    args = parser.parse_args()
    config = MikuConfig.from_yaml(args.config) if args.config else MikuConfig()
    if args.weights_dir:
        config.checkpoints_dir = args.weights_dir
    if args.pbr_turbo:
        config.use_pbr_turbo()
    elif args.albedo_only:
        config.pbr_enabled = False
    try:
        config.validate_weights()
    except FileNotFoundError as error:
        parser.exit(1, str(error) + "\n")
    print(f"Checkpoint layout OK: {config.checkpoints_dir}")


if __name__ == "__main__":
    main()
