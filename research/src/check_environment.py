"""Check required research packages without installing or modifying anything."""

from __future__ import annotations

import importlib.util
import re
import sys
from importlib import metadata


REQUIRED_PACKAGES = {
    "pandas": ("pandas", "2.2"),
    "numpy": ("numpy", "1.26"),
    "scikit-learn": ("sklearn", "1.4"),
    "matplotlib": ("matplotlib", "3.8"),
    "seaborn": ("seaborn", "0.13"),
}
OPTIONAL_ML_PACKAGES = {
    "tensorflow": ("tensorflow", "2.16"),
    "keras": ("keras", "3.0"),
}
MINIMUM_PYTHON = (3, 10)


def numeric_version(version: str) -> tuple[int, ...]:
    """Return the leading numeric version components for minimum checks."""
    parts = re.findall(r"\d+", version)
    return tuple(int(part) for part in parts[:3])


def main() -> int:
    required_package_problems = []
    python_version = sys.version_info[:3]
    print(f"Python: {'.'.join(map(str, python_version))}")
    if python_version[:2] < MINIMUM_PYTHON:
        print("  WARNING: Python 3.10 or newer is required (Python 3.11 is recommended).")
    else:
        print("  OK")

    def check_packages(
        packages: dict[str, tuple[str, str]], required: bool
    ) -> None:
        for distribution, (module_name, minimum) in packages.items():
            try:
                installed = metadata.version(distribution)
            except metadata.PackageNotFoundError:
                installed = None

            module_available = importlib.util.find_spec(module_name) is not None
            if installed is None:
                message = f"{distribution} is missing (minimum {minimum})."
                if required:
                    required_package_problems.append(message)
                    print(f"  ERROR: {message}")
                else:
                    print(f"  WARNING: {message} Optional for Phase 2.")
                continue

            print(f"  {distribution}: installed version {installed} (minimum {minimum})")
            if not module_available:
                message = f"{distribution} is installed but its module cannot be imported."
                if required:
                    required_package_problems.append(message)
                    print(f"    ERROR: {message}")
                else:
                    print(f"    WARNING: {message} Optional for Phase 2.")
                continue

            if numeric_version(installed) < numeric_version(minimum):
                message = f"{distribution} {installed} is below the minimum {minimum}."
                if required:
                    required_package_problems.append(message)
                    print(f"    ERROR: {message}")
                else:
                    print(f"    WARNING: {message} Optional for Phase 2.")
            else:
                print("    OK")

    print("\nRequired Phase 2 packages:")
    check_packages(REQUIRED_PACKAGES, required=True)

    print("\nOptional future ML packages:")
    check_packages(OPTIONAL_ML_PACKAGES, required=False)

    if required_package_problems:
        print("\nEnvironment check failed: required Phase 2 packages need attention.")
        for problem in required_package_problems:
            print(f"- {problem}")
        print("\nThis script does not install or upgrade packages.")
        return 1

    print("\nRequired Phase 2 packages are available. No packages were changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())