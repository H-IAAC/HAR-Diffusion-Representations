"""Download all registered checkpoints into per-model directories."""

import argparse
from pathlib import Path
import sys

# Support both "python benchmarks/download_checkpoints.py" and module execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.scripts.checkpoint_manager import CheckpointManager, DEFAULT_REGISTRY_PATH
from benchmarks.scripts.config.constants import CHECKPOINT_ROOT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download every checkpoint registered for every model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--registry-path", type=Path, default=DEFAULT_REGISTRY_PATH,
        help="YAML checkpoint registry.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=CHECKPOINT_ROOT,
        help="Output root; checkpoints are grouped in model subdirectories.",
    )
    parser.add_argument(
        "--no-progress", action="store_true", help="Hide download progress bars.",
    )
    args = parser.parse_args(argv)
    manager = CheckpointManager(args.registry_path, progress=not args.no_progress)
    output_dir = args.output_dir.expanduser().resolve()
    ready = failed = 0

    for model, entry in manager.models.items():
        for checkpoint_id in entry["checkpoints"]:
            try:
                paths = manager.download(model, checkpoint_id, output_dir / model)
            except (OSError, ValueError, RuntimeError) as error:
                failed += 1
                print(f"Failed {model}/{checkpoint_id}: {error}", file=sys.stderr)
                continue
            ready += 1
            print(f"Ready: {paths.checkpoint_path}")

    print(f"{ready} checkpoint(s) ready, {failed} failed. Output: {output_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
