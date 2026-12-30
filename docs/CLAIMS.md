# Canonical claims

Current quantitative claims of the paper and the follow-up studies. Every
value points to a section of [EVIDENCE.md](EVIDENCE.md), which records the
measurement, the result file and the reproduction or verification command.
The paper tables, the result records and the verification scripts remain the
executable authorities; update this table whenever one of those changes.

| ID | Claim | Canonical value | Evidence |
|---|---|---|---|
| C01 | Fixed-cap generation rate, unscreened to screened | 52.97% (1,996/3,768) -> 70.20% (2,645/3,768) | EVIDENCE 3.1 |
| C02 | Fixed-cap forward winner, unscreened to screened | 1,409 -> 1,791 (+497/-115; +10.14 pp) | EVIDENCE 3.1 |
| C03 | Fixed-cap forward-list retention, three to twelve slots | any correct 2,115 (56.13%) vs 2,350 (62.37%), +235/-0; S winner 1,845 -> 1,855 (+23/-13); refit 1,945 -> 1,957 (+23/-11); among 235 newly retained, 19 correct S winners and 16 refit gains | EVIDENCE 3.2 |
| C04 | Split shortlist vs twelve forward slots, fixed cap | any correct 2,312; S winner 1,861 vs 1,855; refit 1,956 vs 1,957 (+10/-11); split reassignment +113/-18 (+2.52 pp), 93 of 451 selection failures rescued, 20 rescues without a correct finalist | EVIDENCE 3.2 |
| C05 | Timed 768-query experiment, seven methods | on-time successes 3,073 / 3,697 / 3,659 / 3,669 / 3,719 / 3,731 / 3,884; rates 40.78% / 49.06% / 48.55% / 48.69% / 49.35% / 49.51% / 51.54% | EVIDENCE 4.1 |
| C06 | Split shortlist vs mutual RANSAC, timed | +1,022 gained / -211 lost; 811 net; +10.76 pp; scene gains 4.40-14.88 pp; equal-scene 10.09 pp; leave-one-scene-out 9.53-11.81 pp | EVIDENCE 4.2 |
| C07 | Split vs mutual per-pair outcomes | wins/ties/losses 323 / 869 / 64; six wins 537 vs 365; both fail all six on 491 | EVIDENCE 4.2 |
| C08 | Matched native timing, four policies | unscreened 12-forward 42.06% (3,170); screened 3-forward 50.88% (3,834); 12-forward 50.85% (3,832); split 50.38% (3,797); each 1 late in 7,536 | EVIDENCE 5 |
| C09 | Matched screening and split paired changes | screening +872/-210 (+8.78 pp) vs unscreened 12-forward; scene gains 2.08-11.39 pp; leave-one-scene-out 8.24-9.19 pp; split vs 12-forward +97/-132 | EVIDENCE 5 |
| C10 | Pose-threshold sensitivity, split | 19.57% / 40.96% / 51.54% at 5/10/15 deg and 0.10/0.20/0.30 m; tighten translation alone 1,566 (20.78%); tighten rotation alone 2,764 (36.68%) | EVIDENCE 4.3 |
| C11 | Certificate bound audit | 7,119 maps; mean clique bound 63.63% / 84.69% vs pairs 36.09% / 47.07% (3DMatch / 3DLoMatch); 4,542 maps exclude 25% support by cliques, 0 by pairs | EVIDENCE 6 |
| C12 | Smallest-bound selection, 512 draws on 3DLoMatch | smallest clique bound 28.90% pose success vs 29.38% raw FCGF | EVIDENCE 6 |
| C13 | Failure audit of earlier 256-query run | 7,536 trials, 3,425 successes and 4,111 failures, including 1,995 scored candidate, 296 later in stream, 355 reference-fit works, 1,465 neither | EVIDENCE 6 |
| C14 | Open3D 0.20 external baseline, pooled two passes | native 52.07% (3,924), mutual 40.79% (3,074), pool+edge 38.85% (2,928), edge 23.02% (1,735), RANSAC 3.91% (295), FGR 2.10% (158); late 0/20/11/955/757/2,634; 24 threads maximum | EVIDENCE 7.2 |
| C15 | Open3D development-calibration caps | pooled 20 / 4096 / 5120; single passes 20 / 4096 / 5120 and 20 / 3584 / 5120 | EVIDENCE 7.1 |
| C16 | Unseen-scene FPFH transfer check | native 32.00% (624/1,950), fast filter 10.10% (197/1,950), mutual 5.95% (116/1,950); late 2/415/8; 325 pairs, 5 scenes, 3 cm directed overlap radius | EVIDENCE 8 |
| C17 | Lean 4 formalization | 25 theorems; no sorry/admit/user axiom; standard axioms only; scripts/check_lean.py prints LEAN OK | EVIDENCE 2, 9 |
| C18 | Certificate bound violations | 0 reference or fitted inlier violations across 7,119 maps | EVIDENCE 6 |
| C19 | Controlled Blender room two-view registration | native split shortlist 0.32° / 0.0174 m; mutual 0.95° / 0.0533 m; both pass; 48 vs 47 inliers; 768 queries, 0.08 m tolerance, 1 s budget; 2400 × 1800, 256 samples; 13,026 / 13,098 raw points; 406 mutual, 37 consistent; 45 top-1 / 96 top-4; overlays 4,846 / 4,848; 45 of 48 split inliers consistent at reference, 20 shown, 0 amber | EVIDENCE 10 |
| C20 | FCGF inputs and coverage | 525 RedKitchen development pairs; 7 reused scenes, 1,256 pairs, 4 below 768 queries; up to 5,000 targets; seeds 42/43/44, 2 passes, 7,536 calls per method; 0.10 m residual, 15 deg / 0.30 m pose, 2.9 ms verification; bound audit 1,117 + 1,256 entries, 81 shared, 2,292 distinct | EVIDENCE 1, 6 |
| C21 | Screened fixed-cap workload and retention losses | 3,762 of 3,768 reached 256 fits; 964,074 attempts, 964,035 valid, median 3,292.5 draws; lost all correct candidates in 530 vs 295 trials (3 vs 12 slots) | EVIDENCE 3.1, 3.2 |
| C22 | System and matched split timing | system passes 51.59% / 51.49%, matched passes 50.88% / 49.89%; median verification down 54.0% vs mutual; one system overrun on Hotel UC 16→50, search 0.723 ms, refit stage 3.973 ms, total 4.745 ms; Python refit 3,750 correct, 91 late | EVIDENCE 4.1, 5 |
| C23 | Illustrated FCGF cases, pass 1, seed 42, mutual then split | Hotel UMD 1 42→55: 179.77° / 2.220 m (53), 1.89° / 0.045 m (63); MIT study 8→34: 9.93° / 0.146 m (30), 91.61° / 2.506 m (40) | EVIDENCE 4.2 |
| C24 | Historical runs only | earlier shared inputs 51.94% split (2 late) vs 40.98% mutual; earlier shortlist follow-up 52.04% split (0 late) | EVIDENCE 0.2 |
| C25 | Label-blind ETH, single-CPU verification | 713 pairs, 4 sequences, 2,139 trials per row; on-time counts in table order at 2.9 ms: 239 / 205 / 11 / 17 / 5 / 0; 10 ms: 238 / 205 / 5 / 60 / 107 / 0; 30 ms: 238 / 205 / 208 / 162 / 107 / 335 | EVIDENCE 13 |
| C26 | Label-blind low-overlap ETH3D with frozen FCGF | 299 pairs, 4 sequences, 897 trials per row; twelve slots with and without screening at 2.9 ms: 110 / 98 (+40/-28); 10 ms: 109 / 101 (+27/-19); 30 ms: 111 / 95 (+24/-8); three slots: 115 / 112 / 115 | EVIDENCE 14 |
| C27 | Fixed-cap FCGF replay on the same unseen ETH3D pairs | 299 pairs, 897 trials per policy; correct generated 353 vs 265 (+119/-31); correct retained 231 vs 175 (+80/-24); after refit 115 vs 90 (+46/-21); three screened 116; split screened 120 | EVIDENCE 15 |
| C28 | Fixed-prefix and cable correspondence diagnostics | First 256 raw draws: 31,808 screened vs 210,977 unscreened fit attempts; correct generated 176 vs 255; cables 378/29,841 top-1 and 20/1,320 mutual inliers, 33/42 pairs with none; fixed-cap generation 1/126 vs 5/126, neither refit succeeds | EVIDENCE 15 |
| C29 | Bench fixed-cap and timed screening outcomes | Fixed-cap bench correct generated 139 vs 113, retained 93 vs 74, after refit 38 vs 39; timed screened-only/unscreened-only: 2.9 ms 12/18, 10 ms 6/13, 30 ms 8/6; 2.9 ms differing trials mean top-1 support 35.9 vs 33.3 and mutual inlier rate 13.31% vs 12.41% | EVIDENCE 15 |
