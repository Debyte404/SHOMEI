"""Reproducible synthetic sanity checks. Ground truth is evaluation-only."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import numpy as np
from .certificate import certify


def scene(n, seed, epsilon):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n,3)) * np.array([1.0, 1.7, 2.3])
    r, _ = np.linalg.qr(rng.normal(size=(3,3)))
    if np.linalg.det(r) < 0:
        r[:,0] *= -1
    directions = rng.normal(size=(n,3))
    directions /= np.linalg.norm(directions,axis=1,keepdims=True)
    q = p @ r + rng.normal(size=3) + directions * (epsilon * rng.random((n,1)))
    # Shuffle target IDs to avoid relying on source and target row order.
    permutation = rng.permutation(n)
    return rng, p, q[permutation], np.argsort(permutation)


def corruption(rng, truth, frac, mode):
    pred = truth.copy()
    n = len(pred)
    k = min(n, int(round(frac*n)))
    if not k:
        return pred
    if mode == "swap":
        if k < 2: return pred
        selected = rng.choice(n, size=k, replace=False)
        pred[selected] = np.roll(truth[selected], 1)
    elif mode == "collapse":
        k = min(k,n-1)
        selected = rng.choice(n,size=k+1,replace=False)
        pred[selected[1:]] = truth[selected[0]]
    elif mode == "random":
        selected = rng.choice(n,size=k,replace=False)
        offsets = rng.integers(1,n,size=k)
        pred[selected] = (truth[selected] + offsets) % n
    else:
        raise ValueError(mode)
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=128)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.points < 4 or args.seeds < 1:
        parser.error("points >= 4, seeds >= 1")
    if not np.isfinite(args.epsilon) or args.epsilon < 0:
        parser.error("epsilon must be finite and nonnegative")
    rows = []
    for seed in range(args.seeds):
        rng,p,q,truth = scene(args.points,seed,args.epsilon)
        for mode in ("collapse","swap","random"):
            for frac in (0.0,0.1,0.25,0.5):
                pred = corruption(rng,truth,frac,mode)
                c = certify(p,q,pred,args.epsilon)
                actual = int(np.sum(pred != truth))
                if not c.collision_bound <= c.combined_bound <= actual:
                    raise AssertionError(
                        f"Invalid certificate at seed={seed}, mode={mode}, fraction={frac}: "
                        f"collision={c.collision_bound}, combined={c.combined_bound}, actual={actual}"
                    )
                rows.append(dict(seed=seed,mode=mode,fraction=frac,errors=actual,
                                 collision=c.collision_bound,geometry=c.geometry_pair_bound,
                                 combined=c.combined_bound,points=args.points))
    summaries = []
    for mode in ("collapse","swap","random"):
        for frac in (0.0,0.1,0.25,0.5):
            rr = [r for r in rows if r["mode"]==mode and r["fraction"]==frac]
            summaries.append(dict(mode=mode,fraction=frac,**{k:round(mean(r[k] for r in rr),3)
                        for k in ("errors","collision","geometry","combined")}))
    args.output.mkdir(exist_ok=True,parents=True)
    with (args.output/"synthetic_trials.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (args.output/"synthetic_summary.json").write_text(json.dumps(
        dict(config=vars(args)|{"output":str(args.output)},checks=len(rows),violations=0,summary=summaries),
        indent=2),encoding="utf-8")
    print("mode       fraction actual  collision geometry combined")
    for s in summaries: print(f"{s['mode']:10s} {s['fraction']:8.2f} {s['errors']:6.1f} {s['collision']:10.1f} {s['geometry']:8.1f} {s['combined']:8.1f}")
    print(f"{len(rows)} checks; no violations of the conditional certificate.")
    try:
        import matplotlib.pyplot as plt
        fig, axs=plt.subplots(1,3,figsize=(12,3.9),sharey=True)
        for ax,mode in zip(axs,("collapse","swap","random")):
            rr=[r for r in summaries if r["mode"]==mode]
            for key,style in [("errors","k-o"),("collision","C1--s"),("combined","C0-^")]:
                ax.plot([x["fraction"] for x in rr],[x[key]/args.points for x in rr],style,label=key)
            ax.set_title(mode.title());ax.set_xlabel("Injected error fraction");ax.grid(alpha=.2);ax.set_ylim(-.02,.55)
        axs[0].set_ylabel("Rate");axs[-1].legend()
        fig.suptitle("SHOMEI | Synthetic correspondence errors")
        fig.tight_layout();fig.savefig(args.output/"synthetic_summary.png",dpi=180);plt.close(fig)
    except ImportError:
        print("Matplotlib unavailable; CSV and JSON still saved.")

if __name__=="__main__":
    main()
