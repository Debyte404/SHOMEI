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
| C03 | Fixed-cap forward-list retention, three to twelve slots | any correct 2,115 (56.13%) vs 2,350 (62.37%); S winner 1,845 -> 1,855; refit 1,945 -> 1,957 | EVIDENCE 3.2 |
| C04 | Split shortlist vs twelve forward slots, fixed cap | S winner 1,861 vs 1,855; refit 1,956 vs 1,957; reassignment +113/-18 | EVIDENCE 3.2 |
| C05 | Timed 768-query experiment, seven methods | on-time successes 3,073 / 3,697 / 3,659 / 3,669 / 3,719 / 3,731 / 3,884; rates 40.78% / 49.06% / 48.55% / 48.69% / 49.35% / 49.51% / 51.54% | EVIDENCE 4.1 |
| C06 | Split shortlist vs mutual RANSAC, timed | +1,022 gained / -211 lost; 811 net; +10.76 pp; scene gains 4.40-14.88 pp; equal-scene 10.09 pp; leave-one-scene-out 9.53-11.81 pp | EVIDENCE 4.2 |
| C07 | Split vs mutual per-pair outcomes | wins/ties/losses 323 / 869 / 64; six wins 537 vs 365; both fail all six on 491 | EVIDENCE 4.2 |
| C08 | Matched native timing, four policies | unscreened 12-forward 42.06% (3,170); screened 3-forward 50.88% (3,834); 12-forward 50.85% (3,832); split 50.38% (3,797); each 1 late in 7,536 | EVIDENCE 5 |
| C09 | Matched screening and split paired changes | screening +872/-210 (+8.78 pp) vs unscreened 12-forward; split vs 12-forward +97/-132 | EVIDENCE 5 |
| C10 | Pose-threshold sensitivity | 19.57% / 40.96% / 51.54% at 5/10/15 deg; translation-only 20.78%; rotation-only 36.68% | EVIDENCE 4.3 |
| C11 | Certificate bound audit | 7,119 maps; mean clique bound 63.63% / 84.69% vs pairs 36.09% / 47.07% (3DMatch / 3DLoMatch); 4,542 maps exclude 25% support by cliques, 0 by pairs | EVIDENCE 6 |
| C12 | Minimal-certificate selection | smallest clique bound 28.90% pose success vs 29.38% raw FCGF | EVIDENCE 6 |
| C13 | Failure audit of failed trials | 4,111 failed trials: 1,995 scored candidate, 296 later in stream, 355 reference-fit works, 1,465 neither | EVIDENCE 6 |
| C14 | Open3D 0.20 external baseline, pooled two passes | native 52.07% (3,924), mutual 40.79% (3,074), pool+edge 38.85% (2,928), edge 23.02% (1,735), RANSAC 3.91% (295), FGR 2.10% (158); late 0/20/11/955/757/2,634 | EVIDENCE 7.2 |
| C15 | Open3D development-calibration caps | pooled 20 / 4096 / 5120; single passes 20 / 4096 / 5120 and 20 / 3584 / 5120 | EVIDENCE 7.1 |
| C16 | Unseen-scene FPFH transfer check | native 32.00% (624/1,950), fast filter 10.10% (197/1,950), mutual 5.95% (116/1,950); late 2/415/8 | EVIDENCE 8 |
| C17 | Lean 4 formalization | 24 theorems; no sorry/admit/user axiom; standard axioms only; scripts/check_lean.py prints LEAN OK | EVIDENCE 2, 9 |
| C18 | Certificate bound violations | 0 reference or fitted inlier violations across 7,119 maps | EVIDENCE 6 |
| C19 | Controlled Blender room two-view registration | native split shortlist 0.32° / 0.0174 m; mutual 0.95° / 0.0533 m; both pass; 48 vs 47 inliers; 768 queries, 0.08 m tolerance | EVIDENCE 10 |
