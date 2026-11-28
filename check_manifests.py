"""Report distinct targets/sources per pair manifest and check that the manifests share no image.

Usage:
  python check_manifests.py                                  # pairs_val.json pairs_test.json
  python check_manifests.py pairs_val.json pairs_test.json pairs_manifest_updated.json
"""
import argparse
import collections
import json
import os
import sys


def load_pairs(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f).get("pairs", [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifests", nargs="*", default=["pairs_val.json", "pairs_test.json"])
    ap.add_argument("--list", action="store_true", help="Print each target and its pair count.")
    args = ap.parse_args()

    images = {}  # manifest -> set of all image paths (sources and targets)
    targets = {}
    for path in args.manifests:
        if not os.path.exists(path):
            print(f"[SKIP] {path}: not found")
            continue
        pairs = load_pairs(path)
        tgt = collections.Counter(p["tgt_path"] for p in pairs)
        src = {p["src_path"] for p in pairs}
        ids = [p.get("pair_id") for p in pairs]
        counts = sorted(tgt.values())
        print(f"{path}: {len(pairs)} pairs | {len(tgt)} distinct targets | {len(src)} distinct sources | "
              f"pairs per target min={counts[0] if counts else 0} max={counts[-1] if counts else 0}")
        if len(set(ids)) != len(ids):
            print("   [WARN] duplicate pair_ids")
        if src & set(tgt):
            print("   [WARN] an image is used as both source and target")
        if any(p["src_path"] == p["tgt_path"] for p in pairs):
            print("   [WARN] a pair has identical source and target")
        if args.list:
            for t, n in tgt.most_common():
                print(f"   {n:4d}  {t}")
        images[path] = src | set(tgt)
        targets[path] = set(tgt)

    names = list(images)
    bad = False
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            shared_img, shared_tgt = images[a] & images[b], targets[a] & targets[b]
            print(f"{a} vs {b}: shared images = {len(shared_img)}, shared targets = {len(shared_tgt)}")
            bad |= bool(shared_img)
    if bad:
        print("[FAIL] manifests share images")
        sys.exit(1)
    if len(names) > 1:
        print("[OK] no image is shared between manifests")


if __name__ == "__main__":
    main()
