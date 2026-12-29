# Future work and open research leads

This file records exploratory leads and unresolved failure modes that are not
part of the current preprint's claims. Nothing here is a validated method
change or a benchmark result; entries describe what was investigated, what was
observed, and what would be needed before adopting or claiming it.

## 1. Orientation and free-space verification for consensus failures

### Case

The illustrative failure in the paper is the MIT study room pair
(`sun3d-mit_76_studyroom-76-1studyroom2`, fragments 8 → 34, seed 42, first
pass / `results/review_768/pairs.csv.gz`):

- Mutual-neighbor RANSAC: `9.93° / 0.146 m`, 30 inliers, passes the
  `15° / 0.30 m` criterion.
- Split shortlist: `91.61° / 2.506 m`, 40 inliers, fails.

The wrong split pose has more positional inliers, more mutual matches
(19 vs 8), higher descriptor confidence/similarity, stronger shortlist
evidence, more dense cloud overlap (e.g., ~1,349 vs 766 source points within
10 cm of the target), and larger global normal agreement than the true pose.
Naive overlap/ICP/consensus changes therefore do not fix this case.

### Key observation

The split shortlist already produces a passing finalist on this pair. Its
recorded finalist set contains eight unique poses, including:

- a correct finalist at `10.4° / 0.214 m`, and
- the wrong winning pose at `91.6° / 2.506 m`.

The current native/evidence finalist score ranks the wrong pose first
(score `63.8`, 40 inliers) and the correct one eighth (score `47.7`, 34
inliers). This is a finalist-ranking failure, not an absent-proposal failure.

### Signals that separate the two poses on this pair

1. **Oriented surface normals.** Estimate normals from the dense `points`
   cloud in the archive with PCA (`k = 30`) at matched keypoints and orient
   them toward the camera origin. The archive fragments are camera-frame
   clouds (`z > 0`, all points in front of the origin). A soft signed normal
   agreement score over positional inliers (`sum max(dot - 0.5, 0)`) gives
   `14.18` for the correct finalist versus at most `8.94` for the wrong ones.
   On 199 sampled candidate comparisons where exactly one of mutual/split was
   correct, this score selected the correct pose 141 times versus 115 times
   for raw inlier count.
2. **Free-space consistency.** Build a 360×180 spherical depth map of the
   target dense cloud as seen from the camera origin. Transform a deterministic
   sample of the source dense cloud with a candidate pose; source points that
   lie more than 10 cm in front of the nearest observed target surface are
   free-space violations. On the MIT pair, the correct finalist has 0.19%
   violations versus 2.4–9.1% for the wrong finalists. On the same 199
   comparisons, lower violation rate selected the correct pose 147 times
   (~84%) versus ~62% for raw inlier count.

### Why this is not yet a general solution

- On 103 sampled split-failure cases, 74 of 85 reproducible replays already had
  a correct finalist, so ranking is a real bottleneck. But naive reranking by
  free-space/normal terms hurts some already-correct split-pass/both-pass cases;
  many wrong finalists can have low violation because they place source points
  behind target surfaces or outside the target field of view.
- Free-space consistency depends on fragment camera-frame origin assumptions
  and can miss upside-down or occluded wrong poses (observed on other cases).
  Oriented normals catch some of those, but no single score was reliable on its
  own.
- In a sample of 103 both-fail cases, only 20 had a correct finalist, so
  ranking cannot recover most all-fail pairs.
- The experiments used offline replay of recorded fitted-hypothesis counts,
  with some replay mismatches, and a 30k-point subsample for the finalist
  free-space test. No full 1,256-pair × 3-seed × 2-pass benchmark run or
  timing-budget validation has been done.
- The archive's dense `points` arrays are already present in the public
  FCGF `.npz` files, but the current protocol consumes only `xyz` and
  `feature`; using normals/free-space would be an input-protocol expansion that
  must be documented.

### Proposed follow-up

1. Precompute per-fragment keypoint normals from dense clouds (or depth maps)
   and one spherical target depth map per target fragment; verify the
   camera-origin convention across all fragments.
2. Rerank the existing finalists plus the final refit pose with a guarded score
   combining native support, oriented-normal agreement, and a free-space
   violation penalty; include coverage/support guards and keep the existing
   result when evidence is ambiguous.
3. Evaluate on the full held-out benchmark and both timing passes, including
   per-scene and paired outcomes, before changing `docs/CLAIMS.md`,
   `docs/EVIDENCE.md`, the paper, or the default solver.
4. Measure preprocessing and per-candidate cost (or apply only as an optional
   post-search verification stage) against the 2.9 ms verification budget.

Exploratory scripts from this investigation were kept outside the repository
(`%TEMP%\opencode`); this note is the durable record. Do not treat the numbers
above as verified benchmark results until the follow-up is run and checked.
