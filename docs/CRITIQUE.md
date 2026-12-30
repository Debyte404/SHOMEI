# CRITIQUE - an adversarial audit of SHOMEI's claims

This is an attack on our own work. Every verdict is tied to a measurement in
[EVIDENCE.md](EVIDENCE.md), a test or a result record. It separates what the
current records support from what they do not, and lists the remaining ways a
claim could fail.

## Verdict in one paragraph

The certificate is exact real arithmetic: a distance discrepancy above
`2 * epsilon` forces at least one outlier, clique packing bounds the consensus
set, and the Lean 4 development checks 25 related statements with only Lean's
standard axioms. On 7,119 candidate maps, the empirical clique bounds were
never exceeded and no pair-witness bound excluded 25% support. On the reused
seven-scene FCGF 3DLoMatch split, screening raises fixed-cap pose generation
from 52.97% to 70.20% and matched native on-time success from 42.06% to 50.85%.
The timed split shortlist reaches 51.54% on-time vs 40.78% for mutual RANSAC,
but that is a whole-pipeline result and misses one deadline; it does not show a
hard real-time guarantee or a component-level superiority. Twelve-slot
retention helps in 235 trials where three slots lose every correct pose.
The reranker selects a correct pose in 19 of those trials. After refitting,
the wider list gains 23 trials and loses 11 across the full sample. The split list's fixed-cap winner
count is slightly higher before refit (1,861 vs 1,855) and essentially tied
after refit (1,956 vs 1,957). Generalization beyond the seven reused scenes,
FCGF descriptors and 0.10 m tolerance is not established. The Open3D baseline
and the FPFH check address different questions. The first compares solvers
on the same pairs. The second changes both scenes and descriptors.

## What survived, and what is only conditional

| Claim area | Status | Evidence and boundary |
|---|---|---|
| Distance-conflict implication | **Proved** in exact real arithmetic | Paper Proposition 1; `lean/Shomei/Geometry.lean`; conditional on a single rigid motion and residual <= epsilon |
| Clique-packing certificate | **Proved** and empirically consistent | `lean/Shomei/Certificate.lean`; 0 reference/fitted bound violations in 7,119 maps; greedy packing is not claimed optimal |
| Collision floor and combined witness | **Proved** under injective truth, with a common residual bound for correct matches in the geometric combination | `docs/MATH.md` 1, 3, 5; `lean/Shomei/Certificate.lean`; paper explains why repeated targets can both be residual inliers |
| Screening improves fixed-cap pose generation | **Supported on this split and protocol** | 52.97% -> 70.20% generation; 1,409 -> 1,791 forward winners; `docs/paper/fixed_work.csv`, `docs.paper.tools.check` |
| Retention vs selection gap | **Supported** | 235 extra retained, +10 S winners, +12 after refit; split 1,861 vs 1,855 winners, 1,956 vs 1,957 after refit |
| Timed split vs mutual | **Supported for this whole pipeline on reused scenes** | 3,884 vs 3,073 on-time in 7,536 calls; +1,022/-211 paired; 1 late call; not component-isolated |
| Matched native screening gain | **Supported within the shared native controls** | 3,170 -> 3,832 on-time; +872/-210; same solver, schedule and margins; gains of 8.24–9.19 pp omitting each scene in turn; 1 late per policy |
| Blind FCGF fixed-cap replay | **Supported for this roster and cap** | On the same 299 ETH3D pairs, screened generation 353 vs 265 and after-refit success 115 vs 90; a common 256-raw-draw prefix gives 176 vs 255. The fixed cap does not charge screening's longer draw stream. |
| Cable and bench failures | **Mechanism partly diagnosed; not fully isolated** | Cable has 20/1,320 true mutual matches and 33/42 pairs with none. On the bench, screening generates and retains more correct fits at fixed cap, but after-refit is 38 vs 39. Timed losses depend on the budget; the timed archive lacks candidate traces. |
| Split shortlist beats three forward slots under time? | **Not established** | Timed split 50.38% vs three forward 50.88%; fixed-cap near-tie; paper reports this as no evidence for split over a forward list |
| Zero deadline misses or hard deadline | **Not claimed** | One split miss (4.745 ms) and one per matched policy in 7,536 calls; soft target on a general-purpose OS |
| Official 3DMatch recall | **Not claimed** | Custom 15 deg / 0.30 m pose criterion and paired protocol; not the official metric |
| Generalization / blind test | **External FPFH and FCGF evidence** | ETH uses published overlapping laser pairs with FPFH. ETH3D uses 299 derived low-overlap FCGF pairs and four RGB-D scenes. Its roster is selected using reference geometry; predictions are label-blind after the roster is frozen. The main 3DLoMatch scenes were reused during development. |
| Controlled Blender room demo | **Illustration / sanity check only** | Simple textured room, exact Blender camera reference, synthetic clouds with 2.5 mm noise, FPFH and a 1 s demo budget; native 0.32° / 0.0174 m vs mutual 0.95° / 0.0533 m; no real-sensor or 2.9 ms deadline claim |
| Implementation correctness | **Tested, not formally proved** | 77 tests, native differential tests, fuzzing, audit fixes; Lean covers real arithmetic only, not the floating-point guard or C/Python code |

## Code and evidence audit

An independent code audit and follow-up review covered `shomei/`, the C11
scorer, `scripts/`, `tests/`, docs and recorded artifacts, including randomized
differential checks of the native scorer against NumPy models and certificate
fuzzing (500 bounded-noise cases plus zero-epsilon cases). It found and fixed:

- **Boundary and out-of-range draw indexing:** raw float-to-index casts could
  raise `IndexError` at a draw of exactly 1.0, wrap negative/large/NaN draws, or
  drive adaptive guidance out of range. All paths now use a clamped integer
  draw index; shape checks cover direct sampler inputs.
- **Pool and confidence validation:** several public solvers silently accepted
  negative or out-of-range pool indices, float pools or wrong-length/NaN
  confidence. They now validate finite one-dimensional integer pools and
  confidence arrays.
- **RGB-D projection overflow:** rounding an out-of-range projection before
  casting could trigger undefined float-to-int behavior. Coordinates are
  filtered in floating point before casting.
- **Follow-up validation:** non-finite draws, one-row target broadcasting,
  large integer narrowing in the native binding, offline replay through the
  wrong scorer ABI, duplicate replay files, malformed streams, projection
  overflow on tiny depths, and a copied timing pass being accepted as a repeat
  were closed; the verifier now rejects identical passes, checks all seven
  methods, and distinguishes shared fragment pairs from distinct pairs.
- **Documentation consistency:** every numeric claim in README and docs was
  checked against its report/CSV, links were checked, and the paired verifier
  was rerun; CI also runs the standard-library verifiers and tests.

Current test status: 77 tests pass locally with the native Windows DLL; in an
extracted package without the DLL, 13 native tests and one optional-data test
skip. The full audit's
randomized differential campaign was not repeated after every follow-up; the
remaining claim boundary is the recorded test coverage, not a machine-checked
proof of the implementation.

## Corrections to earlier comparisons

- The earlier shared-input run (`results/paired_768*`) gave 51.94% for the
  split shortlist with two misses vs 40.98% for mutual. After input validation,
  `results/review_768*` gives 51.54% with one miss; the earlier record is kept
  but superseded.
- The earlier shortlist study's 52.04% with zero misses was a different run and
  is not a zero-miss guarantee.
- The initial total-system Python comparison (split 51.59%/51.49%) and the
  matched native comparison (split passes 50.88%/49.89%) differ in execution
  order, reserve and control policy. Do not mix their numbers.
- The two Open3D development-calibration passes alone chose edge caps 4096 and
  3584; the frozen held-out caps are the pooled choice 20 / 4096 / 5120.
- The Lean checker originally missed an attributed theorem. The corrected
  count of 25 includes `mem_inlierSet`. No proof or assumption changed.
- The room images previously projected both views with the first lens.
  Correcting the second projection preserved the recorded clouds, matches,
  transforms and inliers. Only 45 of 48 estimated inliers pass the reference
  residual test, although all 20 in the selected illustration do.

## High-priority attacks that remain open

1. **Broader FCGF replication.** The [ETH3D studies](BLIND_FCGF.md)
   repeat the timed screening and shortlist comparisons and add a fixed-cap
   replay under frozen FCGF on four RGB-D scenes. At 2.9 ms screening loses
   six net successes on the bench, and no method succeeds on cable clutter at
   2.9 or 10 ms. At 30 ms, Open3D all-forward RANSAC succeeds once in 126
   trials. The fixed-cap replay is one run on this roster, not an independent
   replication, and its extra draw work is not timed.
2. **Broader solver comparison.** The ETH comparison uses one logical CPU
   and equal wall-clock targets, with public Open3D and upstream SC2-PCR
   implementations. It leaves larger correspondence sets, GPU solver
   configurations, MAC, and TEASER untested.
3. **Hard deadlines.** A worst-case execution and scheduling analysis is absent.
   A run with a hard 2.9 ms constraint or pathological latency would test
   whether reported tail latencies are acceptable.
4. **Certificate assumptions and floating point.** The Lean proof is exact real
   arithmetic. The implementation's `64u max(...)` guard is conservative but not
   machine-checked; inputs approaching overflow or precision limits need
   explicit validation, and a counterexample with valid inputs would matter.
5. **Physical/pose correctness.** The certificate bounds correspondence
   outliers, not whether the returned rigid motion is physically right.
   Symmetric point sets can preserve all distances under a wrong permutation;
   `tests/test_certificate.py` includes a symmetry counterexample, and
   `choose_candidate` is documented as a heuristic, not a guarantee.
6. **Ranking and selection.** The failure audit shows 1,995 of 4,111 failures
   had a correct candidate in the scored prefix. Any improved selector must be
   tested on disconnected scenes; a small certificate bound can come from weak
   evidence (28.90% vs 29.38% raw FCGF in the selection check).

## Active falsifiers

Claims should be revised if any of these is observed:

- a valid-input candidate violating the conflict inequality or clique bound
  outside the documented roundoff guard;
- a fresh-scene replication where screening fails to improve generation or
  matched native on-time success, or where the split/mutual gap disappears;
- a measured run showing systematic deadline misses or a hard-real-time failure
  that invalidates on-time claims;
- a same-protocol external solver that beats the native verifier on the shared
  matches, or a different Open3D cap/thread setting that reverses the recorded
  comparison;
- any pipeline path that uses the reference transform during sampling or
  inference;
- a certificate output that does not correspond to a valid vertex-disjoint
  clique witness, or displayed inlier counts that ignore the stated epsilon.
