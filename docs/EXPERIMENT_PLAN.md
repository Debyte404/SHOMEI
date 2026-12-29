# Research protocol — Phase 1

**Question**: Does an inexpensive geometry-aware certificate help predict failure
or select interventions for learned local correspondence models, compared with
Caustic's count-only bound and conventional confidence scores?

## Scope

1. Phase 0 (present): mathematical witness implementation, unit tests, controlled
   corruption experiments; not ML performance.
2. Phase 1: frozen pretrained 3D descriptors on controlled transforms and then a
   modest subset of a real benchmark. Use exact discrete matched IDs where justified
   or explicitly redefine the certificate for partial/tolerance-based matching.
3. Phase 2: choose among actual descriptor-extraction or preprocessing alternatives
   using the certificate; baseline included; choose on the unlabeled inputs only.
   Hold correct correspondence IDs apart until final evaluation.
4. Phase 3: compare against published approaches; report accuracy, rank statistics,
   abstention/coverage, bound tightness, latency and failure cases. Do not select
   thresholds or favorable inputs on held-out labels.

## Concrete benchmark

- Controlled irregular 3D keypoints: exact IDs, random rigid transforms, known bounded
  perturbations, varied repeated structures and explicit symmetric counterexamples.
- Real data: [3DMatch](https://3dmatch.cs.princeton.edu/) or other licensed RGB-D
  fragments. The exact discrete-ID assumptions are straightforward for synthetic
  matches but may not fit raw real scan samples; first build a common physically
  corresponding keypoint set. Do not treat independent sampled nearest points as
  exact one-to-one identities without justification.
- Learned features: consider the open [FCGF](https://github.com/chrischoy/FCGF) model
  (check model/data licenses, compatibility and local CUDA first). Classical FPFH
  is a reasonable non-ML baseline. HPatches is an alternative for a strict 2D patch
  matching count-only pilot, but arbitrary homographies do not preserve distances.
- Predictions: nearest neighbor target IDs, then candidate rotations/normalizations
  or descriptor scales as appropriate. Keep labels out of candidate ranking.
  Compare mutual NN, ratio tests, and established compatibility graph approaches.
- Include a bijective but incorrect permutation/assignment baseline that exposes
  a zero collision floor. Include symmetric cases and intentionally incorrect
  epsilon to understand why assumptions matter.

## What to report

- Actual wrong count (evaluation only) vs. each certified lower bound.
- Any detected bound violation, its assumptions, and possibly counterexamples.
- Coverage and precision if abstaining. Do not count abstentions as correct.
- Candidate selection gains AND failures versus doing nothing.
- Wall time, N scaling, GPU/CPU and dependency versions, seeds, and raw artifacts.
- Negative results honestly. A paper or portfolio entry must describe actual work
  performed, not intended future experiments.

## Near-term plan

- Day 1: understand the proof, run and reproduce Phase 0 locally, visualize witness
  edges, verify available GPU and environment, select/justify a real data protocol.
- Day 2: implement and run a learned descriptor pilot on a small sample; compare
  certificate with collision-only and confidence baselines. Keep a proper test split.
- Day 3: analyze negative cases, produce plots and a concise write-up. Only include
  accomplished outcomes in a CV or application; label unfinished work as ongoing.
