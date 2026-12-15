#!/usr/bin/env python3
"""Shrink target/ to what fast rebuilds need.

Cargo never deletes old build outputs. Every change of a dependency, feature set or toolchain
leaves a new copy of each affected library beside the old ones, every test or binary built under
a new hash leaves the old binary behind, and on macOS a build with debug info (release and dist
have `debug = 1`) also keeps the object files its binary was linked from, since backtraces read
their line numbers from them; each test binary has its own set. That way target/ reached 55 GB.

For every profile (target/release, target/dist, ...) this deletes
  - older binaries of each test, example, bench and bin target: the newest one stays;
  - compiled units (libraries, proc macros, build scripts and their output, fingerprints) that
    no kept binary is built from and that were not compiled in the last KEEP_RECENT_HOURS: what
    a build of the last day used stays, so switching between, say, `cargo test -p mm-segment`
    and `cargo test --workspace` (which build some crates with different features) does not
    rebuild them each time;
  - object files that no remaining binary and not the installed app reads its line numbers from.
Which units a binary is built from comes from cargo's own fingerprints: each one names the
fingerprint of every unit it was compiled against.

While it works on a profile it holds cargo's locks on it, so a build there waits, and a profile
whose build is running is skipped (the next run gets it).

    scripts/prune_target.py             make_app.sh runs it after its build, and
                                        .githooks/post-commit after each commit
    scripts/prune_target.py --dry-run   say what would be deleted, delete nothing
    scripts/prune_target.py --verbose   also name each file or folder deleted
"""
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

KEEP_RECENT_HOURS = 24
APPS = ["/Applications/Polymix.app/Contents/MacOS/polymix", "dist/Polymix.app/Contents/MacOS/polymix"]
LOCKS = (".cargo-lock", ".cargo-build-lock", ".cargo-artifact-lock")
HASH = re.compile(r"^[0-9a-f]{16}$")
BINARY_KIND = re.compile(r"^(bin|test|example|bench)-")
OUTPUT_DIRS = ("deps", "examples")

DRY = "--dry-run" in sys.argv[1:]
VERBOSE = "--verbose" in sys.argv[1:]


def unit_hash(name):
    """The unit hash in an output name: libfoo-<hash>.rlib, foo-<hash>, foo-<hash>.d, ..."""
    h = name.split(".", 1)[0].rpartition("-")[2]
    return h if HASH.match(h) else None


def blocks(path):
    """Bytes on disk under path."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return 0
    total = st.st_blocks * 512
    if os.path.isdir(path) and not os.path.islink(path):
        for e in os.scandir(path):
            total += blocks(e.path)
    return total


class Profile:
    def __init__(self, path):
        self.path = path
        self.rel = os.path.relpath(path)
        self.freed = 0
        self.counts = defaultdict(int)
        self.gone = set()

    def remove(self, path, what):
        if path in self.gone or not os.path.lexists(path):
            return
        self.gone.add(path)
        self.freed += blocks(path)
        self.counts[what] += 1
        if VERBOSE:
            print(f"  {what:12s} {os.path.relpath(path)}")
        if DRY:
            return
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass

    def lock(self):
        """Cargo's locks on this profile, or None when a build (or another prune) holds one."""
        fds = []
        for name in LOCKS:
            p = os.path.join(self.path, name)
            if not os.path.exists(p):
                continue
            fd = os.open(p, os.O_RDWR)
            fds.append(fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                for f in fds:
                    os.close(f)
                return None
        return fds

    def read_units(self):
        """Fingerprint folder of each unit: its package, kinds, the fingerprints it was compiled
        against and when it was last compiled. Also fingerprint hex -> units carrying it."""
        units, by_fingerprint, by_lib_name = {}, defaultdict(set), defaultdict(set)
        fp_root = os.path.join(self.path, ".fingerprint")
        for d in os.listdir(fp_root):
            pkg, _, h = d.rpartition("-")
            if not HASH.match(h):
                continue
            folder = os.path.join(fp_root, d)
            u = dict(pkg=pkg, folder=folder, kinds=[], deps=[], deps_known=True, mtime=None)
            for f in os.listdir(folder):
                p = os.path.join(folder, f)
                if f == "invoked.timestamp":
                    u["mtime"] = os.stat(p).st_mtime
                elif f.endswith(".json"):
                    try:
                        with open(p) as fh:
                            for dep in json.load(fh).get("deps", []):
                                u["deps"].append((dep[1], int(dep[3]).to_bytes(8, "little").hex()))
                    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError):
                        u["deps_known"] = False
                elif not f.startswith(("dep-", "output-")):
                    u["kinds"].append(f)
                    try:
                        with open(p) as fh:
                            by_fingerprint[fh.read().strip()].add(h)
                    except OSError:
                        pass
                    if f.startswith("lib-"):
                        by_lib_name[f[4:]].add(h)
            units[h] = u
        return units, by_fingerprint, by_lib_name

    def prune(self):
        units, by_fingerprint, by_lib_name = self.read_units()

        # 1. Older binaries of each target. A binary whose unit has no fingerprint is never fresh.
        newest = {}
        for sub in OUTPUT_DIRS:
            folder = os.path.join(self.path, sub)
            for f in os.listdir(folder) if os.path.isdir(folder) else []:
                p = os.path.join(folder, f)
                h = unit_hash(f)
                if "." in f or not h or not os.path.isfile(p) or not os.access(p, os.X_OK):
                    continue
                u = units.get(h)
                kind = next((k for k in u["kinds"] if BINARY_KIND.match(k)), None) if u else None
                if not kind:
                    continue
                key = (u["pkg"], kind)
                m = os.stat(p).st_mtime
                if key in newest and newest[key][0] >= m:
                    self.remove_binary(p)
                else:
                    if key in newest:
                        self.remove_binary(newest[key][1])
                    newest[key] = (m, p, h)
        root_units = {h for _, _, h in newest.values()}

        # 2. Units no kept binary is built from and not compiled lately.
        recent = time.time() - KEEP_RECENT_HOURS * 3600
        root_units |= {h for h, u in units.items() if u["mtime"] is None or u["mtime"] >= recent}
        kept, stack, unsure = set(), list(root_units), False
        while stack:
            h = stack.pop()
            if h in kept or h not in units:
                continue
            kept.add(h)
            u = units[h]
            unsure |= not u["deps_known"]
            for name, fingerprint in u["deps"]:
                found = by_fingerprint.get(fingerprint)
                if not found:
                    # Rebuilt since this unit was compiled: keep every library of that name.
                    found = by_lib_name.get(name) or {
                        x for x, v in units.items() if v["pkg"].replace("-", "_") == name}
                stack.extend(found)
        if unsure:
            print(f"{self.rel}: a fingerprint could not be read, so no libraries are deleted")
        else:
            dead = set(units) - kept
            for sub in OUTPUT_DIRS:
                folder = os.path.join(self.path, sub)
                for f in os.listdir(folder) if os.path.isdir(folder) else []:
                    h = unit_hash(f)
                    if h and not f.endswith(".rcgu.o") and (h in dead or h not in units):
                        self.remove(os.path.join(folder, f), "unit")
            folder = os.path.join(self.path, "build")
            for d in os.listdir(folder) if os.path.isdir(folder) else []:
                if d.rpartition("-")[2] in dead:
                    self.remove(os.path.join(folder, d), "unit")
            for h in dead:
                self.remove(units[h]["folder"], "fingerprint")

        # 3. Object files no remaining binary reads its line numbers from.
        binaries = [os.path.join(self.path, f) for f in os.listdir(self.path)]
        for sub in OUTPUT_DIRS:
            folder = os.path.join(self.path, sub)
            binaries += [os.path.join(folder, f) for f in os.listdir(folder)] if os.path.isdir(folder) else []
        binaries = [p for p in binaries + APPS if not p.endswith(".o") and not p.endswith(".rlib")
                    and os.path.isfile(p) and os.access(p, os.X_OK) and p not in self.gone]
        with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
            used = set().union(*pool.map(debug_map_objects, binaries)) if binaries else set()
        for sub in OUTPUT_DIRS:
            folder = os.path.join(self.path, sub)
            for f in os.listdir(folder) if os.path.isdir(folder) else []:
                if f.endswith(".rcgu.o") and f not in used:
                    self.remove(os.path.join(folder, f), "object")

    def remove_binary(self, path):
        for p in (path, path + ".d", path + ".dSYM"):
            self.remove(p, "binary" if p == path else "binary-extra")


def debug_map_objects(binary):
    """File names of the object files a binary's debug map points to."""
    try:
        out = subprocess.run(["nm", "-ap", binary], capture_output=True, text=True,
                             errors="replace").stdout
    except OSError:
        return set()
    names = set()
    for line in out.splitlines():
        i = line.find(" OSO ")
        if i >= 0:
            names.add(line[i + 5:].rsplit("/", 1)[-1])
    return names


def profiles(target):
    for d in sorted(os.listdir(target)):
        p = os.path.join(target, d)
        if os.path.isdir(os.path.join(p, ".fingerprint")):
            yield p
        elif os.path.isdir(p):  # target/<triple>/<profile>
            for d2 in sorted(os.listdir(p)):
                p2 = os.path.join(p, d2)
                if os.path.isdir(os.path.join(p2, ".fingerprint")):
                    yield p2


def gb(n):
    return f"{n / 1e9:.1f} GB"


def main():
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    target = os.path.abspath(os.environ.get("CARGO_TARGET_DIR") or "target")
    if not os.path.isdir(target):
        return
    total_freed = 0
    for path in profiles(target):
        prof = Profile(path)
        fds = prof.lock()
        if fds is None:
            print(f"{prof.rel}: skipped, a build is running there")
            continue
        try:
            prof.prune()
        finally:
            for fd in fds:
                os.close(fd)
        total_freed += prof.freed
        if prof.freed:
            c = prof.counts
            print(f"{prof.rel}: {'would free' if DRY else 'freed'} {gb(prof.freed)} "
                  f"({c['binary']} old binaries, {c['fingerprint']} unused units, "
                  f"{c['object']} object files)")
    print(f"target/: {'would free' if DRY else 'freed'} {gb(total_freed)}, "
          f"{gb(blocks(target)) if not DRY else gb(blocks(target) - total_freed)} left")


if __name__ == "__main__":
    main()
