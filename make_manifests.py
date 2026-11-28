"""Create disjoint validation / test pair manifests from CelebA-HQ.

Disjoint means: no image is shared between the two splits,
no source and target within a pair are
the same image, and no two images (one in each split) are judged the same person.

Identity is judged by either
  (a) exact identity labels, if --identity-file and --mapping-file are given
      (identity_CelebA.txt from the original CelebA + CelebA-HQ-to-CelebA-mapping.txt), or
  (b) otherwise, cosine similarity of IR152 embeddings above --same-id-thresh (approximate).
The victim model is never used here.

Usage (from the repo root, on the cluster):
  python make_manifests.py --img-dir data/CelebAMask-HQ/CelebA-HQ-img --n-val 30 --n-test 100
"""
import argparse
import json
import os
import random

import numpy as np


def load_identity_groups(identity_file, mapping_file, names):
    """Return {image_name: identity_id} using CelebA labels, or None for images without one."""
    orig_to_id = {}
    with open(identity_file) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                orig_to_id[parts[0]] = parts[1]
    hq_to_orig = {}
    with open(mapping_file) as f:
        next(f)  # header: idx orig_idx orig_file
        for line in f:
            parts = line.split()
            if len(parts) == 3:
                hq_to_orig[f"{parts[0]}.jpg"] = parts[2]
    return {n: orig_to_id.get(hq_to_orig.get(n, ""), None) for n in names}


def embed_images(paths, batch=64):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms
    from utils import get_fr_model

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_fr_model("IR152", device=dev).eval()
    tfm = transforms.Compose([transforms.Resize((112, 112)), transforms.ToTensor(),
                              transforms.Normalize([0.5] * 3, [0.5] * 3)])
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            x = torch.stack([tfm(Image.open(p).convert("RGB")) for p in paths[i:i + batch]]).to(dev)
            out.append(F.normalize(model(x), p=2, dim=1).cpu())
    return torch.cat(out).numpy()


def cluster_by_threshold(sim, thr):
    """Union-find over pairs with similarity > thr. Returns a cluster id per image."""
    n = sim.shape[0]
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ii, jj = np.where(np.triu(sim > thr, k=1))
    for a, b in zip(ii, jj):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return [find(i) for i in range(n)]


def make_pairs(idx, cluster_of, sim, n_pairs, rng, thr):
    """Pair distinct images; src and tgt must be different clusters (and below thr if sim given)."""
    idx = list(idx)
    rng.shuffle(idx)
    half = len(idx) // 2
    srcs, tgts = idx[:half], idx[half:]
    pairs, used = [], set()
    for s in srcs:
        if len(pairs) == n_pairs:
            break
        for t in tgts:
            if t in used or cluster_of[t] == cluster_of[s]:
                continue
            if sim is not None and sim[s, t] > thr:
                continue
            pairs.append((s, t))
            used.add(t)
            break
    if len(pairs) < n_pairs:
        raise RuntimeError(f"Could only build {len(pairs)} of {n_pairs} pairs; use a larger --pool.")
    return pairs


def make_pairs_round_robin(idx, cluster_of, sim, n_pairs, k, rng, thr):
    """Fixed set of k target identities; source j is paired with target j % k (as in main.py's fallback).

    Targets come from k distinct identity clusters. Sources never share a cluster with any target.
    """
    idx = list(idx)
    rng.shuffle(idx)
    targets, used_clusters = [], set()
    for i in idx:
        if cluster_of[i] not in used_clusters:
            targets.append(i)
            used_clusters.add(cluster_of[i])
        if len(targets) == k:
            break
    if len(targets) < k:
        raise RuntimeError(f"Only {len(targets)} distinct identities available for {k} targets; use a larger --pool.")
    sources = [i for i in idx if i not in set(targets) and cluster_of[i] not in used_clusters]
    pairs, used = [], set()
    for j in range(n_pairs):
        t = targets[j % k]
        s = next((s for s in sources if s not in used and (sim is None or sim[s, t] <= thr)), None)
        if s is None:
            raise RuntimeError(f"Could only build {len(pairs)} of {n_pairs} pairs; use a larger --pool.")
        pairs.append((s, t))
        used.add(s)
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", default="data/CelebAMask-HQ/CelebA-HQ-img")
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--pool", type=int, default=None,
                    help="Images sampled before splitting (default: 4x the images needed).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--same-id-thresh", type=float, default=0.2279,
                    help="IR152 cosine above which two images count as the same person (FAR=0.001 threshold).")
    ap.add_argument("--identity-file", default=None)
    ap.add_argument("--mapping-file", default=None)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--round-robin-targets", type=int, default=0,
                    help="If > 0, use this many fixed target identities per split and pair source j with "
                         "target j %% K (round-robin). Validation and test use different target identities. "
                         "0 = every pair gets its own target.")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    names = sorted(f for f in os.listdir(args.img_dir) if f.lower().endswith((".jpg", ".png")))
    need = 2 * (args.n_val + args.n_test)
    pool_n = args.pool or min(len(names), need * 4)
    pool = rng.sample(names, pool_n)
    paths = [os.path.join(args.img_dir, n) for n in pool]
    print(f"[INFO] {len(names)} images found; sampled pool of {pool_n}")

    sim = None
    if args.identity_file and args.mapping_file:
        ids = load_identity_groups(args.identity_file, args.mapping_file, pool)
        unknown = sum(v is None for v in ids.values())
        print(f"[INFO] using identity labels ({unknown} images without a label are treated as unique)")
        label_to_cluster, cluster_of = {}, []
        for k, n in enumerate(pool):
            lab = ids[n] if ids[n] is not None else f"__unique_{k}"
            cluster_of.append(label_to_cluster.setdefault(lab, len(label_to_cluster)))
    else:
        print("[INFO] no identity labels given: approximating identity with IR152 embeddings")
        emb = embed_images(paths)
        sim = emb @ emb.T
        cluster_of = cluster_by_threshold(sim, args.same_id_thresh)
    n_clusters = len(set(cluster_of))
    print(f"[INFO] {n_clusters} identity clusters in the pool")

    # Assign whole clusters to a split, so no identity appears on both sides.
    clusters = {}
    for i, c in enumerate(cluster_of):
        clusters.setdefault(c, []).append(i)
    order = list(clusters)
    rng.shuffle(order)
    val_idx, test_idx = [], []
    for c in order:
        (val_idx if len(val_idx) < 2 * args.n_val + 10 else test_idx).extend(clusters[c])
    if len(test_idx) < 2 * args.n_test:
        raise RuntimeError("Not enough images for the test split; increase --pool.")

    if args.round_robin_targets > 0:
        k = args.round_robin_targets
        val_pairs = make_pairs_round_robin(val_idx, cluster_of, sim, args.n_val, k, rng, args.same_id_thresh)
        test_pairs = make_pairs_round_robin(test_idx, cluster_of, sim, args.n_test, k, rng, args.same_id_thresh)
        print(f"[INFO] round-robin over {k} target identities per split")
    else:
        val_pairs = make_pairs(val_idx, cluster_of, sim, args.n_val, rng, args.same_id_thresh)
        test_pairs = make_pairs(test_idx, cluster_of, sim, args.n_test, rng, args.same_id_thresh)

    def write(pairs, name):
        data = {"pairs": [{"pair_id": f"{os.path.splitext(pool[s])[0]}__to__{os.path.splitext(pool[t])[0]}",
                           "src_path": paths[s], "tgt_path": paths[t], "text": "portrait photo"}
                          for s, t in pairs]}
        out = os.path.join(args.out_dir, name)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        return {pool[i] for p in pairs for i in p}, out

    val_imgs, vpath = write(val_pairs, "pairs_val.json")
    test_imgs, tpath = write(test_pairs, "pairs_test.json")

    # Verify the guarantees instead of assuming them.
    assert not (val_imgs & test_imgs), "images shared between splits"
    if sim is not None:
        vi = [pool.index(n) for n in val_imgs]
        ti = [pool.index(n) for n in test_imgs]
        cross = sim[np.ix_(vi, ti)]
        print(f"[CHECK] max cross-split IR152 similarity: {cross.max():.3f} (threshold {args.same_id_thresh})")
        assert cross.max() <= args.same_id_thresh, "possible same identity across splits"
    print(f"[OK] {len(val_pairs)} val pairs -> {vpath}; {len(test_pairs)} test pairs -> {tpath}")


if __name__ == "__main__":
    main()
