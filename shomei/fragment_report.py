"""Aggregate held-out matching and registration measurements."""
from collections import defaultdict
from itertools import combinations
from math import ceil
import numpy as np


SCORES = {
    "collision": "collision_count",
    "pair": "pair_bound",
    "clique": "clique_bound",
    "confidence": "confidence",
    "mutual": "mutual_count",
}


def rank(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts + 1) / 2)[inverse]


def spearman(x, y):
    a, b = rank(x), rank(y)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def risk_at_coverage(scores, failures, coverage):
    # Fractionally accept the threshold group so tie order cannot favor a score.
    num_kept = len(scores) * coverage
    boundary = np.sort(scores)[int(np.ceil(num_kept)) - 1]
    ahead, tied = scores < boundary, scores == boundary
    return float((failures[ahead].sum() + failures[tied].mean() * (num_kept - ahead.sum())) / num_kept)


def per_group(pairs, candidates, support_rates):
    baseline_rows = [row for row in candidates if row["candidate"] == "fcgf"]
    baseline_wrong = np.array([1 - row["reference_inliers"] / row["n"] for row in baseline_rows])
    baseline_failure = np.array([not row["pose_success"] for row in baseline_rows])
    lengths = np.array([row["n"] for row in pairs])
    selectors = {}
    for name in pairs[0]["selectors"]:
        selected = [pair["selectors"][name] for pair in pairs]
        baseline = [pair["selectors"]["fixed_fcgf"] for pair in pairs]
        delta = np.array([s["reference_inliers"] - b["reference_inliers"] for s, b in zip(selected, baseline)])
        selector = {
            "mean_inlier_rate": float(np.mean([row["reference_inliers"] / n for row, n in zip(selected, lengths)])),
            "pose_success_rate": float(np.mean([row["pose_success"] for row in selected])),
            "inlier_wins_ties_losses_vs_fcgf": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
        }
        if "seed_pool" in selected[0]:
            pool = sum(row["seed_pool"] for row in selected)
            selector.update(seed_coverage=pool / int(lengths.sum()),
                            seed_precision=sum(row["seed_inliers"] for row in selected) / pool if pool else None)
        selectors[name] = selector

    discrimination = {}
    for name, score in SCORES.items():
        if name == "confidence":
            risk_score = -np.array([row[score] for row in baseline_rows])
        else:
            direction = -1 if name == "mutual" else 1
            risk_score = direction * np.array([row[score] / row["n"] for row in baseline_rows])
        discrimination[name] = {
            "spearman_with_outlier_rate": spearman(risk_score, baseline_wrong),
            "pose_failure_rate_at_coverage": {
                str(coverage): risk_at_coverage(risk_score, baseline_failure, coverage)
                for coverage in (0.25, 0.50, 0.75, 1.0)
            },
        }

    within_pair = defaultdict(list)
    for row in candidates:
        within_pair[row["scene"], row["source"], row["target"]].append(row)
    concordance = {name: [0.0, 0] for name in SCORES}
    for rows in within_pair.values():
        for a, b in combinations(rows, 2):
            observed = a["reference_inliers"] - b["reference_inliers"]
            if observed == 0:
                continue
            for name, field in SCORES.items():
                sign = 1 if name in ("confidence", "mutual") else -1
                product = sign * (a[field] - b[field]) * observed
                concordance[name][0] += 1 if product > 0 else 0.5 if product == 0 else 0
                concordance[name][1] += 1

    pruning = {
        (pair["scene"], pair["source"], pair["target"], name)
        for pair in pairs for name in pair["certificate_pruned_candidates"]
    }
    full_wall = sum(row["ransac_ms"] for row in candidates)
    saved_wall = sum(row["ransac_ms"] for row in candidates
                     if (row["scene"], row["source"], row["target"], row["candidate"]) in pruning)
    # The first candidate is needed to establish an incumbent. A production
    # pruning-only search never needs to compute a certificate for that fit.
    pruning_overhead = sum(row["certificate_ms"] for row in candidates if row["candidate"] != "fcgf")
    return {
        "pair_count": len(pairs),
        "candidate_count": len(candidates),
        "selectors": selectors,
        "baseline_failure_ranking": discrimination,
        "within_pair_concordance": {
            name: score / total if total else None for name, (score, total) in concordance.items()
        },
        "oracle_best_candidate_inlier_rate": float(np.mean([
            max(row["reference_inliers"] / row["n"] for row in rows) for rows in within_pair.values()
        ])),
        "reference_bound_violations": sum(row["clique_bound"] > row["n"] - row["reference_inliers"] for row in candidates),
        "clique_strictly_tighter_than_pair": sum(row["clique_bound"] > row["pair_bound"] for row in candidates),
        "mean_pair_bound_rate": float(np.mean([row["pair_bound"] / row["n"] for row in candidates])),
        "mean_clique_bound_rate": float(np.mean([row["clique_bound"] / row["n"] for row in candidates])),
        "mean_reference_outlier_rate": float(np.mean([1 - row["reference_inliers"] / row["n"] for row in candidates])),
        "proved_infeasible_candidate_counts": {
            str(rate): {
                "disjoint_pairs": sum(row["n"] - row["pair_bound"] < ceil(row["n"] * rate) for row in candidates),
                "cliques": sum(row["n"] - row["clique_bound"] < ceil(row["n"] * rate) for row in candidates),
            }
            for rate in support_rates
        },
        "consensus_pruning_replay": {
            "candidate_fits_prunable": len(pruning),
            "alternative_candidate_fits": len(candidates) - len(pairs),
            "full_ransac_ms": full_wall,
            "estimated_pruned_ransac_ms_including_certificate": full_wall - saved_wall + pruning_overhead,
        },
        "median_certificate_ms": float(np.median([row["certificate_ms"] for row in candidates])),
        "median_ransac_ms": float(np.median([row["ransac_ms"] for row in candidates])),
        "median_matching_ms": float(np.median([pair["matching_ms"] for pair in pairs])),
        "median_pair_ms_including_io_and_evaluation": float(np.median([pair["elapsed_ms"] for pair in pairs])),
    }


def summarize(pairs, candidates, support_rates):
    groups = {}
    for benchmark in sorted({pair["benchmark"] for pair in pairs}):
        group = [pair for pair in pairs if pair["benchmark"] == benchmark]
        rows = [row for row in candidates if row["benchmark"] == benchmark]
        groups[benchmark] = per_group(group, rows, support_rates)
        groups[benchmark]["by_scene"] = {
            scene: per_group([p for p in group if p["scene"] == scene],
                             [r for r in rows if r["scene"] == scene], support_rates)
            for scene in sorted({p["scene"] for p in group})
        }
    return groups
