"""Verify that the generated public bundle still contains the frontend source.

The Pages workflow builds ``dist`` from ``web/static``. This check exists to
make that relationship explicit and to fail loudly if a generated artifact is
edited or copied incompletely before deployment.
"""

from __future__ import annotations

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STATIC_SOURCE = ROOT / "web" / "static"
SOURCE_ONLY = {"README.md", "config.js"}


def check_bundle(bundle: Path) -> list[str]:
    errors: list[str] = []
    for source in sorted(STATIC_SOURCE.rglob("*")):
        if not source.is_file() or source.name in SOURCE_ONLY:
            continue
        relative = source.relative_to(STATIC_SOURCE)
        target = bundle / relative
        if not target.exists():
            errors.append(f"missing generated file: {target}")
            continue
        if source.read_bytes() != target.read_bytes():
            errors.append(f"generated file differs from source: {relative}")

    for expected in ("index.html", "app.js", "styles.css", ".nojekyll", "config.js"):
        if not (bundle / expected).exists():
            errors.append(f"missing required public file: {bundle / expected}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Check generated GitHub Pages frontend files.")
    parser.add_argument("--bundle", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    errors = check_bundle(args.bundle.resolve())
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"public bundle frontend is synchronized: {args.bundle.resolve()}")


if __name__ == "__main__":
    main()
