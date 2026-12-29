"""Controlled RGB-D pair construction and label-free candidate comparison.

Reference pose/depth are used ONLY to form a matched subset and reference IDs.
This is not a blind registration benchmark; the pair set is oracle-filtered.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .certificate import certify

@dataclass(frozen=True)
class PairSet:
    source: np.ndarray
    target: np.ndarray
    source_xy: np.ndarray
    target_xy: np.ndarray
    truth: np.ndarray
    reference_residual: np.ndarray

def backproject(xy, depth, k):
    xy = np.asarray(xy)
    z = depth[xy[:,1], xy[:,0]]
    return np.column_stack(((xy[:,0]-k[0,2])*z/k[0,0],
                            (xy[:,1]-k[1,2])*z/k[1,1], z))

def build_pairs(depth_a, depth_b, k, relative, epsilon, seed, stride=16, limit=256):
    """Depth in meters, relative transform maps camera a into camera b."""
    if stride < 1 or limit < 2 or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Use a positive stride, at least two points and a finite nonnegative tolerance")
    h,w = depth_a.shape
    hb,wb = depth_b.shape
    yy,xx = np.mgrid[stride//2:h:stride,stride//2:w:stride]
    xy = np.column_stack((xx.ravel(),yy.ravel()))
    a = backproject(xy,depth_a,k)
    valid = np.isfinite(a).all(axis=1) & (a[:,2]>0)
    xy,a = xy[valid],a[valid]
    moved = a @ relative[:3,:3].T + relative[:3,3]
    valid = np.isfinite(moved).all(axis=1) & (moved[:,2]>0)
    xy,a,moved = xy[valid],a[valid],moved[valid]
    # A point arbitrarily close to the camera plane can project to infinity.
    with np.errstate(over="ignore"):
        projected = np.rint(np.column_stack((k[0,0]*moved[:,0]/moved[:,2]+k[0,2],
                                             k[1,1]*moved[:,1]/moved[:,2]+k[1,2])))
    # Filter in floating point before casting so overflow cannot wrap into a valid pixel.
    valid = (np.isfinite(projected).all(axis=1) & (projected[:,0]>=0) & (projected[:,0]<wb) &
             (projected[:,1]>=0) & (projected[:,1]<hb))
    xy,a,moved,projected = xy[valid],a[valid],moved[valid],projected[valid]
    target_xy = projected.astype(int)
    b = backproject(target_xy,depth_b,k)
    residual = np.linalg.norm(moved-b,axis=1)
    ok = np.flatnonzero(np.isfinite(residual)&(b[:,2]>0)&(residual<=epsilon))
    rng = np.random.default_rng(seed)
    keep = []
    used = set()
    for i in rng.permutation(ok):
        coord = tuple(target_xy[i])
        if coord not in used:
            used.add(coord); keep.append(i)
        if len(keep)==limit: break
    if len(keep)<2:
        raise ValueError("Fewer than two unique reference matches")
    keep = np.asarray(keep,dtype=int)
    perm = rng.permutation(len(keep))
    return PairSet(a[keep],b[keep][perm],xy[keep],target_xy[keep][perm],
                   np.argsort(perm),residual[keep])

def evaluate_candidates(pairs, candidates, epsilon):
    """Returns raw metrics and selectors; selection uses only bound or scores."""
    rows = {}
    for name,(pred,margin) in candidates.items():
        t = perf_counter()
        report = certify(pairs.source,pairs.target,pred,epsilon)
        ms = (perf_counter()-t)*1000
        rows[name] = dict(n=report.n, collision_bound=report.collision_bound,
                          geometry_bound=report.geometry_pair_bound,
                          combined_bound=report.combined_bound,
                          confidence_margin=float(margin), certificate_ms=ms)
    choices = {"baseline": "baseline",
               "collision": min(rows,key=lambda n:rows[n]["collision_bound"]),
               "geometry": min(rows,key=lambda n:rows[n]["geometry_bound"]),
               "combined": min(rows,key=lambda n:rows[n]["combined_bound"]),
               "confidence": max(rows,key=lambda n:rows[n]["confidence_margin"])}
    # Only after all selectors have been fixed, reveal reference labels.
    for name,(pred,_) in candidates.items():
        row = rows[name]
        row["wrong"] = int(np.count_nonzero(pred!=pairs.truth))
        row["accuracy"] = 1-row["wrong"]/row["n"]
        if row["combined_bound"]>row["wrong"]:
            raise AssertionError("Reference IDs violate certificate assumptions")
    return rows,choices
