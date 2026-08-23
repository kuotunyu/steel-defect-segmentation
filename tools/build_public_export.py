"""Build an audited clean export containing only exact allowlisted files."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from tools.release_audit import POLICY_PATH, _policy_entries, audit_release


def build_public_export(root: Path, destination: Path) -> None:
    """Copy an audited source tree to a new destination and audit the result."""
    root = root.resolve()
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"destination already exists: {destination}")
    source_errors = audit_release(root)
    if source_errors:
        raise ValueError("source release audit failed: " + "; ".join(source_errors))
    policy = json.loads((root / POLICY_PATH).read_text(encoding="utf-8"))
    entries, policy_errors = _policy_entries(policy)
    if policy_errors:
        raise ValueError("publication policy invalid: " + "; ".join(policy_errors))
    destination.mkdir(parents=True)
    for relative in sorted(entries):
        source = root / relative
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    destination_errors = audit_release(destination)
    if destination_errors:
        raise ValueError("destination release audit failed: " + "; ".join(destination_errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    build_public_export(args.root, args.destination)
    print(f"Built audited public export at {args.destination.resolve()}")


if __name__ == "__main__":
    main()
