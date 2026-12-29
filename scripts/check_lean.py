"""check_lean.py -- build the Lean 4 formalization and prove it is complete.

  python scripts/check_lean.py

1. `lake build` in lean/ must exit 0.
2. No `sorry`, `admit` or `axiom` in lean/Shomei/*.lean.
3. `#print axioms` for every theorem in THEOREMS must report only Lean's
   standard axioms (propext, Classical.choice, Quot.sound).
4. Every `theorem` in lean/Shomei/*.lean is listed in THEOREMS.

Prints LEAN OK on success. This requires Lean 4 + Mathlib, installed with
Elan and cached with `lake exe cache get` (see lean/README.md).
"""
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEAN = os.path.join(ROOT, "lean")
SRC = os.path.join(LEAN, "Shomei")
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}

# theorem -> where it is used in the mathematical write-up
THEOREMS = {
    "Shomei.distance_discrepancy_le_of_inliers":
        "Math.md 2 / paper Proposition (pair distance implication)",
    "Shomei.not_both_inliers_of_conflict":
        "Math.md 2 / paper Proposition (conflict excludes two inliers)",
    "Shomei.not_conflict_of_inliers":
        "Math.md 2 / paper Proposition (inliers never conflict)",
    "Shomei.all_inlier_triple_has_no_conflict":
        "paper sampling: all-inlier triple survives screening",
    "Shomei.conflicting_triple_not_all_inliers":
        "paper: a conflicting triple cannot consist entirely of inliers",
    "Shomei.card_inter_le_one_of_independent_of_clique":
        "paper Proposition (at most one inlier per clique)",
    "Shomei.clique_sub_card_le_diff":
        "paper Proposition (clique contributes |A| - 1 outliers)",
    "Shomei.clique_packing_bound":
        "paper Proposition (clique-packing bound)",
    "Shomei.inlierSet_isIndependent":
        "paper Proposition (inliers are an independent set)",
    "Shomei.rigid_inlier_upper_bound":
        "paper Proposition (at most n - L inliers for every rigid motion)",
    "Shomei.residual_certificate_outlier_bound":
        "Math.md 5 (residual certificate lower bound)",
    "Shomei.skip_candidate_of_certificate_bound":
        "Math.md 5 (fixed-order incumbent skip rule)",
    "Shomei.collision_floor_on_subset":
        "Math.md 1 / 3 (collision floor on remaining vertices)",
    "Shomei.collision_floor":
        "Math.md 1 (L_collision = n - |image(a)|)",
    "Shomei.combined_witness_bound":
        "Math.md 3 (disjoint pairs plus collision floor)",
    "Shomei.combined_witness_bound_of_pose":
        "Math.md 3 (combined witness from geometric/duplicate conflicts)",
    "Shomei.card_orderedTriple":
        "paper sampling: M(M-1)(M-2) ordered distinct triples",
    "Shomei.card_allInlierTriple":
        "paper sampling: I(I-1)(I-2) all-inlier ordered distinct triples",
    "Shomei.descFactorial_three":
        "paper sampling: falling-factorial identity",
    "Shomei.cast_descFactorial_three":
        "paper sampling: rational P3 numerator/denominator",
    "Shomei.all_inlier_probability":
        "paper sampling: P3 = I(I-1)(I-2)/(M(M-1)(M-2))",
    "Shomei.all_inlier_triple_survives_conflict_screen":
        "paper sampling: exact-arithmetic all-inlier survival",
    "Shomei.card_inlier_survivors":
        "paper sampling: all-inlier samples are survivors",
    "Shomei.screening_conditional_fraction":
        "paper sampling: conditional fraction P3 / a",
}


def find_lake():
    exe = shutil.which("lake")
    if exe:
        return exe
    for candidate in (
        os.path.join(os.environ.get("ELAN_HOME", ""), "bin", "lake.exe"),
        os.path.expanduser("~/.elan/bin/lake"),
    ):
        if candidate and os.path.exists(candidate):
            return candidate
    raise SystemExit("lake not found: install Elan or put its bin directory on PATH")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    fails = []
    build = subprocess.run([find_lake(), "build"], cwd=LEAN, capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
    output = "\n".join(line for line in (build.stdout + build.stderr).splitlines()
                       if "module system" not in line)
    if build.returncode != 0:
        print(output[-4000:])
        fails.append("lake build failed")
    else:
        print("lake build: OK")

    bad = re.compile(r"\b(sorry|admit|axiom)\b")
    files = sorted(f for f in os.listdir(SRC) if f.endswith(".lean"))
    declared = set()
    for name in files:
        text = open(os.path.join(SRC, name), encoding="utf-8").read()
        code = re.sub(r"/-.*?-/", "", text, flags=re.S)
        code = re.sub(r"--.*", "", code)
        for match in bad.finditer(code):
            fails.append("%s: forbidden '%s'" % (name, match.group(0)))
        for match in re.finditer(r"^\s*(?:private\s+|protected\s+)?theorem\s+([A-Za-z0-9_']+)",
                                 code, flags=re.M):
            declared.add("Shomei." + match.group(1))
    print("sources scanned: %d files; theorems declared: %d" % (len(files), len(declared)))
    if declared != set(THEOREMS):
        for name in sorted(declared - set(THEOREMS)):
            fails.append("theorem not listed in THEOREMS: %s" % name)
        for name in sorted(set(THEOREMS) - declared):
            fails.append("listed theorem missing from sources: %s" % name)

    probe = os.path.join(LEAN, "AxiomProbe.lean")
    with open(probe, "w", encoding="utf-8") as handle:
        handle.write("module\n\npublic import Shomei\n")
        for name in THEOREMS:
            handle.write("#print axioms %s\n" % name)
    try:
        result = subprocess.run([find_lake(), "env", "lean", "AxiomProbe.lean"],
                                cwd=LEAN, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
    finally:
        if os.path.exists(probe):
            os.remove(probe)
    text = result.stdout + result.stderr
    if result.returncode != 0:
        print(text[-3000:])
        fails.append("axiom probe failed")
    blocks = re.findall(
        r"'([\w.]+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)", text)
    seen = {name: {a.strip() for a in axioms.split(",") if a.strip()}
            for name, axioms in blocks}
    for name in THEOREMS:
        if name not in seen:
            fails.append("no axiom report for %s" % name)
            continue
        extra = seen[name] - ALLOWED
        tag = "OK" if not extra else "EXTRA " + ",".join(sorted(extra))
        print("  %-64s %s" % (name, tag))
        if extra:
            fails.append("%s uses %s" % (name, sorted(extra)))

    if fails:
        print("LEAN FAIL")
        for failure in fails:
            print("  -", failure)
        return 1
    print("LEAN OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
