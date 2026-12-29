"""Select lightweight validation only for documentation-only PR diffs."""

import os
from pathlib import Path
import subprocess


def docs_only(paths: list[str]) -> bool:
    # LICENSE is a packaging input. Keep other documentation consumed by
    # tools or tests out of this selection.
    return bool(paths) and all(
        path in {"README.md", "AGENTS.md", "patches/README.md"}
        or (path.startswith("docs/") and path.endswith(".md"))
        for path in paths
    )


def changed_paths(base: str, head: str = "HEAD", *, cwd: Path | None = None) -> list[str]:
    if not base:
        return []
    # A move into docs must still account for the removed native input.
    output = subprocess.check_output([
        "git", "diff", "--no-renames", "--ignore-submodules=none",
        "--name-only", "-z", base, head, "--",
    ], cwd=cwd)
    return os.fsdecode(output[:-1]).split("\0") if output else []


def main() -> None:
    try:
        selected = docs_only(changed_paths(os.environ.get("BASE_SHA", "")))
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"Could not classify the diff. Running full validation. {error}")
        selected = False
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(f"docs_only={str(selected).lower()}\n")


if __name__ == "__main__":
    main()
