"""Recompute paper-specific diagnostics. Run as a module from the project root."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
import csv
import gzip
import json
import re

from scripts.verify_paired_results import checked_passes, DEFAULT_FOLDERS, METHODS

NATIVE_FOLDERS = (Path("results/native_review"), Path("results/native_review_replay"))
NATIVE_POLICIES = (
    "native_shortlist_refit_unscreened",
    "native_shortlist_refit_three",
    "native_shortlist_refit_forward",
    "native_shortlist_refit_large",
)
PAPER = Path(__file__).resolve().parents[1]
SYSTEM_LABELS = ("Mutual RANSAC", "Python filter", "Python filter with refit", "Native filter",
                 "Native single winner", "Native three finalists", "Native split shortlist + refit")
LIST_LABELS = ("3 forward", "12 forward", "6 forward + 6 alternate")
ETH_LABELS = {
    "shomei": "SHOMEI split",
    "shomei_forward": "SHOMEI forward",
    "open3d_ransac": "RANSAC reciprocal",
    "open3d_ransac_all": "RANSAC all forward",
    "open3d_fgr": "FGR",
    "sc2_pcr": "SC$^2$-PCR",
}
FCGF_LABELS = {
    **ETH_LABELS,
    "shomei_screened": "12 forward, screened",
    "shomei_unscreened": "12 forward, unscreened",
    "shomei_three": "3 forward, screened",
}


def check_eth(tables):
    report = json.loads(Path("results/blind_eth/report.json").read_text(encoding="utf-8"))
    totals = {(row["method"], row["budget_ms"]): row for row in report["groups"] if row["scene"] == "all"}
    for method, label in ETH_LABELS.items():
        cells = []
        for budget in ("2.9", "10", "30"):
            row = totals[method, budget]
            cells.extend((f'{row["on_time_correct"]:,}', f'{row["late"]:,}'))
        tables["eth"].append((label, *cells))


def check_fcgf(tables):
    path = Path("results/blind_fcgf/report.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    totals = {(row["method"], row["budget_ms"]): row for row in report["groups"] if row["scene"] == "all"}
    for method, label in FCGF_LABELS.items():
        cells = tuple(f'{totals[method, budget]["on_time_correct"]:,}' for budget in ("2.9", "10", "30"))
        tables["fcgf"].append((label, *cells))


def check_tables(expected):
    """Compare every published data cell and row label with the trial-level aggregates."""
    source = (PAPER / "main.tex").read_text(encoding="utf-8")
    for label, wanted in expected.items():
        body = source.split(r"\label{tab:" + label + "}", 1)[1].split(r"\bottomrule", 1)[0]
        body = body.split(r"\midrule", 1)[1].replace(r"\midrule", "")
        body = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", body).replace(r"\%", "%")
        rows = [tuple(cell.strip() for cell in row.split("&"))
                for row in body.split(r"\\") if row.strip()]
        check(len(rows) == len(wanted), f"Table {label}: row count")
        for actual, target in zip(rows, wanted):
            check(actual == target, f"Table {label}: got {actual}, expected {target}")
    cited = {key.strip() for group in re.findall(r"\\cite\{([^}]+)\}", source) for key in group.split(",")}
    keys = re.findall(r"^@\w+\{([^,]+),", (PAPER / "refs.bib").read_text(encoding="utf-8"), re.M)
    check(len(keys) == len(set(keys)), "Duplicate bibliography key")
    check(set(keys) == cited, f"Missing citations: {cited-set(keys)}, unused entries: {set(keys)-cited}")
    print(f"Checked {sum(map(len, expected.values()))} LaTeX table rows and {len(keys)} citation keys.")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream)


def check_native(original_pairs, tables):
    methods = ("mutual", "fast_filter", "certificate_refit", "native_filter", *NATIVE_POLICIES)
    passes, pairs = checked_passes(NATIVE_FOLDERS, methods)
    check(pairs == original_pairs, "native comparison used different pair or pool sizes")
    scored = defaultdict(list)
    for folder in NATIVE_FOLDERS:
        for row in rows(folder / "pairs.csv.gz"):
            scored[row["method"]].append(int(row["scored_hypotheses"]))
    expected = (
        (1653, 1517, 358, 1.125, 3.238),
        (1943, 1891, 276, 1.045, 3.239),
        (1944, 1888, 275, 1.112, 3.201),
        (1917, 1880, 251, 1.126, 2.940),
    )
    labels = (("Off", LIST_LABELS[1]), *(("On", label) for label in LIST_LABELS))
    for method, target, label in zip(NATIVE_POLICIES, expected, labels):
        first, second = (list(p[method].values()) for p in passes)
        elapsed = [row[1] for row in first + second]
        summary = (sum(row[0] for row in first), sum(row[0] for row in second), median(scored[method]),
                   round(median(elapsed), 3), round(max(elapsed), 3))
        check(summary == target and sum(t > 2.9 for t in elapsed) == 1, method)
        count = summary[0] + summary[1]
        tables["native"].append((*label, f"{count:,}", f"{100*count/len(elapsed):.2f}%",
                                 f"{summary[2]:g}", f"{summary[3]:.3f}", f"{summary[4]:.3f}",
                                 str(sum(t > 2.9 for t in elapsed))))
        print(method, summary)
    for a, b, gain, loss in ((0, 2, 872, 210), (2, 3, 97, 132), (2, 1, 116, 114)):
        old, new = NATIVE_POLICIES[a], NATIVE_POLICIES[b]
        deltas = [int(p[new][k][0]) - int(p[old][k][0]) for p in passes for k in p[old]]
        check((deltas.count(1), deltas.count(-1)) == (gain, loss), (old, new))


def main():
    passes, pairs = checked_passes(DEFAULT_FOLDERS)
    tables = {label: [] for label in ("native", "timed", "threshold", "fixed", "eth", "fcgf")}
    check_native(pairs, tables)
    trials = defaultdict(list)
    for folder in DEFAULT_FOLDERS:
        for row in rows(folder / "pairs.csv.gz"):
            trials[row["method"]].append(row)
    thresholds = [(5, .10), (10, .20), (15, .30), (15, .10), (5, .30)]
    target = [[1097,2369,3073,1203,2030], [1409,2919,3697,1521,2551], [1407,2958,3659,1527,2556],
              [1329,2873,3669,1435,2503], [1213,2870,3719,1331,2470], [1136,2817,3731,1245,2401],
              [1475,3087,3884,1566,2764]]
    for m, want, label in zip(METHODS, target, SYSTEM_LABELS):
        data = trials[m]
        outcomes = [sum(1 for r in data if r["rotation_error_deg"] and float(r["rotation_error_deg"]) <= a
                        and float(r["translation_error_m"]) <= t and float(r["verify_ms"]) <= 2.9)
                    for a,t in thresholds]
        check(outcomes == want, m)
        elapsed = sorted(float(r["verify_ms"]) for r in data)
        p = (len(elapsed)-1)*.99
        q = int(p)
        p99 = elapsed[q]+(p-q)*(elapsed[q+1]-elapsed[q])
        scores = median(int(r["scored_hypotheses"]) for r in data)
        combined = median(float(r["verify_ms"]) + float(r["match_ms"]) for r in data)
        rates = tuple(f"{100*n/len(data):.2f}" for n in outcomes[:3])
        tables["timed"].append((label, f"{outcomes[2]:,}", rates[2]+"%", f"{scores:g}",
                                str(sum(t > 2.9 for t in elapsed)), f"{median(elapsed):.3f}",
                                f"{p99:.3f}", f"{max(elapsed):.3f}", f"{combined:.3f}"))
        if m not in ("certificate_refit", "native_filter"):
            tables["threshold"].append((label.replace(" split shortlist", " split"), *rates))
        print(m, outcomes, "median scored", median(int(r["scored_hypotheses"]) for r in data),
              "p99 ms", round(p99,3))

    method = "native_shortlist_refit_large"
    diff = {k:sum(int(p[method][k+(s,)][0])-int(p["mutual"][k+(s,)][0])
                  for p in passes for s in (42,43,44)) for k in pairs}
    check((sum(x>0 for x in diff.values()),sum(x<0 for x in diff.values())) == (323,64), "pair outcomes")
    omitted = [mean(x for k,x in diff.items() if k[0]!=scene)*100/6 for scene in {k[0] for k in pairs}]
    print("leave-one-scene-out range",min(omitted),max(omitted))

    fixed = list(rows(Path(__file__).resolve().parents[1] / "fixed_work.csv"))
    keys = {(r["scene"], int(r["source"]), int(r["target"]), int(r["seed"])) for r in fixed}
    check(len(fixed) == len(keys) and keys == passes[0]["mutual"].keys(), "fixed-cap trials")
    for r in fixed:
        check(0 < int(r["valid"]) <= int(r["fitted"]) <= 256 and int(r["unscreened_fits"]) == 256,
              "fit cap")
        for policy in ("three","twelve","split"):
            check(int(r[policy+"_ranked"]) <= int(r[policy+"_oracle"]), "selection without retention")
            check(int(r[policy+"_oracle"]) <= int(r["screened_generated"]), "retention without generation")
        check(int(r["unscreened_forward"]) <= int(r["unscreened_generated"]), "unscreened generation")
    check(sum(int(r["unscreened_generated"]) for r in fixed) == 1996, "unscreened generation total")
    check(sum(int(r["screened_generated"]) for r in fixed) == 2645, "screened generation total")
    for name, expected in [("three",[2115,1791,1845,1945]),("twelve",[2350,1791,1855,1957]),
                           ("split",[2312,1791,1861,1956])]:
        totals = [sum(int(r[name+"_"+col]) for r in fixed) for col in ("oracle","forward","ranked","refit")]
        check(totals == expected, name)
        label = LIST_LABELS[len(tables["fixed"])]
        tables["fixed"].append((label, *(f"{totals[i]:,}" for i in (0, 2, 3))))
        print(name, totals)
    check(sum(int(r["unscreened_forward"]) for r in fixed)==1409,"unscreened baseline")
    for old,new,gain,loss in [("unscreened_forward","three_forward",497,115),
                              ("split_ranked","split_refit",113,18),("twelve_refit","split_refit",10,11)]:
        change = [int(r[new])-int(r[old]) for r in fixed]
        check((change.count(1),change.count(-1))==(gain,loss), (old,new))

    maps = list(rows(Path("results/fragment_heldout_full/candidates.csv")))
    check(len(maps)==7119, "fragment records")
    for r in maps:
        n, base, bound, gt, fit = (int(r[k]) for k in ("n","pair_bound","clique_bound",
                                                        "reference_inliers","fit_inliers"))
        check(base < bound <= n - max(gt,fit), "clique witness")
    check(sum(int(r["n"])-int(r["clique_bound"]) < .25*int(r["n"]) for r in maps)==4542,"exclusions")
    for tag in ("3DMatch","3DLoMatch"):
        group = [r for r in maps if r["benchmark"] == tag]
        print(tag, [round(100*mean(int(r[k])/int(r["n"]) for r in group),2)
                    for k in ("pair_bound","clique_bound")])
    check_eth(tables)
    check_fcgf(tables)
    check_tables(tables)
    print("Paper checks passed.")


if __name__ == "__main__":
    main()
