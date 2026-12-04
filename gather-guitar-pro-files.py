import os
from collections import defaultdict
from glob import glob
from pathlib import Path

def find_files_glob(pattern: str, root: str | Path = ".") -> list[Path]:
    """
    Find files matching a glob pattern under root, recursively.

    Example pattern: "*.py", "**/*.py", "data/**/*.csv"
    If a pattern does not include '**', it will be treated as recursive under the root.
    """
    root = Path(root)

    # Ensure recursion even if user passes "*.py"
    if "**" not in pattern:
        pattern = f"**/{pattern}"

    matches = [Path(p) for p in glob(str(root / pattern), recursive=True)]
    return [p for p in matches if p.is_file()]

if __name__ == "__main__":
    roots = ["Documents", "Downloads", "Desktop"]
    matches = []
    for root in roots:
        matches.extend(find_files_glob("**/*.gp*", root=root))

    for p in matches:
        print(p)
    print(f"Found {len(matches)} files matching pattern '**/*.gp*' under root '.':")
    file_locations = defaultdict(list)
    for p in matches:
        file_locations[p.stem].append(p)

    for k, v in file_locations.items():
        if len(v) > 1:
            print(f"{len(v)} {k}: {v}")
            paths = [f'"{str(p)}"' for p in v]
            cmd = ["ls", "-lrt", *paths]
            os.system(" ".join(cmd))
        if len(v) == 1:
            # print(f"  {k}: {v[0]}  {v[0].parent}")
            if "Documents/Guitar Pro" not in str(v[0]):
                print(v[0],  f"Documents/Guitar Pro/{v[0].name}")
