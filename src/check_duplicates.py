"""Check for exact-duplicate images inside / across train and test (data leakage)."""
import hashlib
import os
import sys
from collections import defaultdict

from config import IMAGES_DIR

remove = "--remove" in sys.argv
seen = defaultdict(list)
for root, _, files in os.walk(IMAGES_DIR):
    for f in files:
        p = os.path.join(root, f)
        with open(p, "rb") as fh:
            seen[hashlib.md5(fh.read()).hexdigest()].append(p)

dups = {h: ps for h, ps in seen.items() if len(ps) > 1}
cross = [ps for ps in dups.values() if {("/test/" in p) for p in ps} == {True, False}]
print(f"{sum(len(p) for p in seen.values())} images, {len(dups)} duplicate groups, "
      f"{len(cross)} groups shared between train and test")
if remove:
    n = 0
    for ps in dups.values():
        # keep the test copy if one exists (so the test set is unchanged), drop the rest
        keep = next((p for p in ps if "/test/" in p), ps[0])
        for p in ps:
            if p != keep:
                os.remove(p); n += 1
    print(f"removed {n} duplicate files")
