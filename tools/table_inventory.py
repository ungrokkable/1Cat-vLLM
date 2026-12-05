"""Which translation units actually get a codebook table?

The table is a per-TU `__constant__`, so the number the loader must reach is the
number of TUs that *transitively* include nvfp4_codebook.cuh -- not the number of
files that mention it. MIN_DECODERS is only useful if it tracks that set, and the
runbook's "expect N tables" is only useful if N is real.

Scans every .cu under csrc/sm70_turbomind that CMakeLists.txt names, and resolves
the include graph. Reports the count and the chain for each hit.
"""
import re
import sys
from pathlib import Path, PurePath

REPO = Path(sys.argv[1] if len(sys.argv) > 1 else r"c:\dev\1Cat-vLLM")
ROOT = REPO / "csrc" / "sm70_turbomind"
CMAKE = REPO / "CMakeLists.txt"
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^">]+)[">]', re.M)

SEARCH = [
    ROOT / "lmdeploy" / "src",   # "src/turbomind/..." style
    ROOT / "lmdeploy",           # "src/turbomind/..." from the lmdeploy root
    ROOT / "ops",
    ROOT,
    REPO / "csrc",
    REPO,
]


def listed_sources():
    text = CMAKE.read_text(encoding="utf-8", errors="replace")
    names = set(re.findall(r'"([^"]*?([\w/]+\.(?:cu|cpp)))"', text))
    out = []
    # Match on basename rather than globbing: some CMake entries are absolute or
    # carry variable prefixes, and rglob rejects anything that looks non-relative.
    by_name = {}
    for p in ROOT.rglob("*.cu"):
        by_name.setdefault(p.name, []).append(p)
    for p in ROOT.rglob("*.cpp"):
        by_name.setdefault(p.name, []).append(p)
    for entry in names:
        base = PurePath(entry[0]).name
        out.extend(by_name.get(base, []))
    return sorted(set(out))


def resolve(inc, from_file):
    for base in [from_file.parent] + SEARCH:
        try:
            p = (base / inc).resolve()
        except OSError:
            continue
        if p.is_file():
            return p
    return None


def walk(src, chain, seen, depth=0):
    """Returns the chain that reaches the header, or None."""
    src = src.resolve()
    if depth > 30 or src in seen:
        return None
    seen = seen | {src}
    try:
        text = src.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for inc in INCLUDE_RE.findall(text):
        if inc.endswith("nvfp4_codebook.cuh"):
            return chain + [src.name]
        p = resolve(inc, src)
        if p is not None:
            got = walk(p, chain + [src.name], seen, depth + 1)
            if got:
                return got
    return None


def main():
    srcs = listed_sources()
    if not srcs:
        print("no sources found")
        return 1
    hits = []
    for s in srcs:
        chain = walk(s, [], set())
        if chain:
            hits.append((s, chain))
    print(f"{len(srcs)} sm70_turbomind sources named by CMakeLists; "
          f"{len(hits)} reach the codebook table\n")
    for s, chain in hits:
        print(f"  {s.name:<34} {' -> '.join(chain[1:])}")
    print(f"\nMIN_DECODERS should be <= {len(hits)} to be satisfiable, and close "
          "enough to it to catch a regression.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
