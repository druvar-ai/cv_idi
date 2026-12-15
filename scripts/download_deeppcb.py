"""Reproducible DeepPCB dataset setup script (MIT License, tangsanli5201/DeepPCB)."""

import argparse
import shutil
import subprocess
from pathlib import Path


REPO_URL = "https://github.com/tangsanli5201/DeepPCB.git"


def download_deeppcb(target_dir: Path, force: bool = False) -> Path:
    """Clone DeepPCB dataset repository (shallow) and verify structure."""
    target_dir = target_dir.resolve()
    if target_dir.exists() and (target_dir / "PCBData" / "trainval.txt").exists():
        if not force:
            print(f"DeepPCB already present at {target_dir}")
            return target_dir
        shutil.rmtree(target_dir)

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"Cloning {REPO_URL} into {target_dir} ...")
    subprocess.run(
        ["git", "clone", "--depth", "1", REPO_URL, str(target_dir)],
        check=True,
    )

    trainval = target_dir / "PCBData" / "trainval.txt"
    test_txt = target_dir / "PCBData" / "test.txt"
    license_file = target_dir / "LICENSE"
    if not (trainval.exists() and test_txt.exists() and license_file.exists()):
        raise RuntimeError(f"DeepPCB download incomplete at {target_dir}")

    print(f"DeepPCB ready at {target_dir} (LICENSE preserved).")
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download DeepPCB dataset reproducibly.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/deeppcb_full"),
        help="Destination directory for DeepPCB clone.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    args = parser.parse_args()
    download_deeppcb(args.output_dir, force=args.force)


if __name__ == "__main__":
    main()
