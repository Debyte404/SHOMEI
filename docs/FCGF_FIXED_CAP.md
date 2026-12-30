# Fixed-cap FCGF replay and failure analysis

This replay uses the same 299 held-out ETH3D pairs, frozen FCGF features and
seeds as the [timed evaluation](BLIND_FCGF.md). The roster has 42 cable,
88 mannequin, 120 bench and 49 laboratory pairs. Each pair is evaluated with
seeds 42, 43 and 44, giving 897 pair--seed trials per policy. The prediction
stage reads the roster and features, not the reference transforms. Scoring
starts after predictions, candidate poses and their hashes have been written.

## Equal-fit comparison

Each treatment uses the same 32,768-triple random stream for its seed and the
same mutual-match pool. The screened arm rejects geometrically inconsistent
triples until it reaches 256 fit opportunities. The unscreened arm fits the
first 256 distinct-index triples. Both then use the same fitting kernel,
forward score, finalist ranking and refit rule. The screened stream therefore
examines more raw draws. This is an equal-fit comparison, not a timing
measurement.

The 12-slot control gives the direct screening comparison. The 3-slot and
6-forward/6-alternate policies use the same screened proposal stream and
isolate retention and ranking effects.

| Policy | Any correct fit | Correct finalist retained | Forward-score winner | Combined-score winner | After refit |
|---|---:|---:|---:|---:|---:|
| 12 forward, screened | 353 | 231 | 101 | 99 | 115 |
| 12 forward, unscreened | 265 | 175 | 75 | 75 | 90 |
| 3 forward, screened | 353 | 150 | 101 | 100 | 116 |
| 6 forward + 6 alternate, screened | 353 | 209 | 101 | 106 | 120 |

Each entry is out of 897 trials. The 12-slot screened control gains 119 and
loses 31 trials with at least one correct fit. It gains 80 and loses 24 in
retention and gains 46 and loses 21 after refitting. The screened stream
examines a median 2,986 raw triples per trial to reach the fit cap; the
unscreened stream consumes a median 273. The extra draw work is not charged
by this protocol.

## Equal raw-prefix diagnostic

A second comparison applies both treatments to exactly the first 256 raw
triples from each seed stream. Over 897 trials, screening accepts 31,808 fit
opportunities and the unscreened control accepts 210,977. At this common
prefix, the screened candidates include a correct pose in 176 trials, versus
255 without screening. This diagnostic fixes proposal exposure, so the two
arms do not receive the same number of fits. It is separate from the equal-fit
comparison above.

## Cable and bench outcomes

On `cables_3`, only 378 of 29,841 top-1 matches are within the 10 cm reference
residual. The mutual pool contains 20 such matches among 1,320, and 33 of the
42 pairs have none. The first four descriptor choices cover 892 source
queries. Overlap spans 10.09--29.95%, with a median of 18.53%, so the sequence
is not uniquely low-overlap within the selected set. At the 256-fit cap, a
screened stream generates a correct pose in 1 of 126 pair--seed trials and an
unscreened stream in 5. Neither retains a correct pose after the finalist and
refit stages. Sparse correspondence support is consistent with the failure,
but these counts do not prove it is the only cause.

On `sfm_bench`, the screened 256-fit stream generates at least one correct
pose in 139 trials, compared with 113 unscreened. The 12-slot lists retain a
correct pose in 93 and 74 trials, respectively. After ranking and refitting,
the counts are 38 screened and 39 unscreened. In the separate timed archive,
the screened control wins 12 and loses 18 trials at 2.9 ms, wins 6 and loses
13 at 10 ms, then wins 8 and loses 6 at 30 ms. Among the 2.9 ms bench trials
that differ, mean top-1 support is 35.9 in screened-only wins and 33.3 in
unscreened-only wins; mean mutual-match inlier rates are 13.31% and 12.41%.
Those small differences do not explain the timing result. The fixed-cap
replay shows that screening can find and retain more correct candidates on
this sequence, while the ranker and refit erase that advantage. The timed
records do not contain candidate-level traces, so the short-deadline loss
cannot be assigned to a specific rejected hypothesis or stage.

## Records and reproduction

The archive under [`results/blind_fcgf_fixedcap`](../results/blind_fcgf_fixedcap)
contains the frozen protocol, per-trial predictions, candidate and finalist
poses, post-hoc outcomes, per-pair correspondence support and a summary
report. `protocol.json` commits to the roster, features, seed stream and
prediction files. `score_manifest.json` records the reference-label hash
used only by the scorer. The public archive does not include raw ETH3D depth
archives or the local label staging directory.

With the prepared feature cache and locally staged labels from
[`BLIND_FCGF.md`](BLIND_FCGF.md), run from the repository root:

```powershell
python -m scripts.fcgf_fixed_cap predict --output .cache/fcgf_fixedcap
python -m scripts.fcgf_fixed_cap score --directory .cache/fcgf_fixedcap
```

Prediction pins the process to the same single logical CPU as the timed FCGF
run. Scoring checks the committed labels, roster, features, candidate slices
and paired trial keys before recomputing the summaries.
