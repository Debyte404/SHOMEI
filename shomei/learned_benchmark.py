"""Pretrained ResNet RGB-D matching pilot (registered/projected matched subsets)."""
import argparse
import csv
import json
from pathlib import Path
from itertools import combinations
from time import perf_counter
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models.feature_extraction import create_feature_extractor
from .rgbd import build_pairs, evaluate_candidates

def read_poses(path):
    lines = path.read_text().splitlines()
    if len(lines)%5: raise ValueError("Invalid five-line trajectory records")
    poses=[]
    for i in range(0,len(lines),5):
        pose=np.array([list(map(float,l.split())) for l in lines[i+1:i+5]])
        # Decimal trajectory logs round rotations; project onto SO(3) so the
        # reference residual uses a proper rigid transform.
        u,_,vt=np.linalg.svd(pose[:3,:3])
        d=np.eye(3); d[2,2]=np.linalg.det(u@vt)
        pose[:3,:3]=u@d@vt
        poses.append(pose)
    return poses

def data_files(root, dataset):
    if dataset=="redwood":
        colors=sorted((root/"color").glob("*.jpg"))
        depth=sorted((root/"depth").glob("*.png"))
        k=np.array(json.loads((root/"camera_primesense.json").read_text())["intrinsic_matrix"]).reshape(3,3).T
        poses=read_poses(root/"trajectory.log")
    else:
        colors=sorted((root/"image").glob("*.jpg"))
        depth=sorted((root/"depth").glob("*.png"))
        poses=read_poses(root/"scene"/"key.log")
        k=np.array([[525.,0,319.5],[0,525.,239.5],[0,0,1.]])
    if not len(colors)==len(depth)==len(poses): raise ValueError("Dataset frame counts differ")
    return colors,depth,poses,k

def load_depth(path):
    return np.asarray(Image.open(path),dtype=np.float64)/1000.0

@torch.inference_mode()
def features(path, model, device):
    a=np.array(Image.open(path).convert("RGB"),dtype=np.float32)/255.0
    rgb=torch.from_numpy(a).permute(2,0,1).unsqueeze(0).to(device)
    mean=rgb.new_tensor([0.485,0.456,0.406])[None,:,None,None]
    std=rgb.new_tensor([0.229,0.224,0.225])[None,:,None,None]
    maps=model((rgb-mean)/std)
    # Sample nine color offsets over a 9 x 9 neighborhood.
    return (a.shape[:2], {"color": rgb, **maps})

def sample(maps, xy):
    (h,w),fields=maps
    result={}
    for name,ft in fields.items():
        if name=="color":
            coords=np.concatenate([xy+[dx,dy] for dy in (-4,0,4) for dx in (-4,0,4)])
        else:
            coords=xy
        g=np.stack((2*(coords[:,0]+0.5)/w-1,2*(coords[:,1]+0.5)/h-1),axis=1)
        grid=torch.as_tensor(g,dtype=ft.dtype,device=ft.device)[None,None]
        descriptors=F.grid_sample(ft,grid,mode="bilinear",padding_mode="border",align_corners=False)[0,:,0].T
        if name=="color":
            descriptors=descriptors.reshape(9,len(xy),3).transpose(0,1).reshape(len(xy),27)
        result[name]=F.normalize(descriptors,dim=1)
    return result

def match(a,b):
    scores=a@b.T
    vals,ids=scores.topk(2,dim=1)
    return ids[:,0].cpu().numpy(),float((vals[:,0]-vals[:,1]).mean().item()),scores

def greedy_bijection(scores):
    # Highest-score available pair, repeat. Explicitly not optimal assignment.
    s=scores.detach().cpu().numpy()
    n,m=s.shape
    used_a=set(); used_b=set(); pred=np.full(n,-1,dtype=int)
    for index in np.argsort(-s.ravel(),kind="stable"):
        i,j=divmod(int(index),m)
        if i in used_a or j in used_b: continue
        used_a.add(i); used_b.add(j); pred[i]=j
        if len(used_a)==n: break
    return pred

def run(args):
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; use project CUDA venv or explicitly --device cpu")
    torch.hub.set_dir(str(Path(".cache/torch").resolve()))
    model=create_feature_extractor(resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval(),
                                   return_nodes={"layer1":"layer1","layer2":"layer2","layer3":"layer3"}).to(device).eval()
    colors,depth_paths,poses,k=data_files(args.data,args.dataset)
    selected=list(combinations(range(len(colors)),2))
    if args.dataset=="fountain":
        selected=[(i,j) for i,j in selected if j-i<=3]
    if args.max_pairs: selected=selected[:args.max_pairs]
    cache={}; raw=[]; summary=[]; skips=[]
    for i,j in selected:
        # Open3D logs store camera-to-world poses; reference relative pose is b^-1 a.
        relative=np.linalg.inv(poses[j])@poses[i]
        try:
            pairs=build_pairs(load_depth(depth_paths[i]),load_depth(depth_paths[j]),k,relative,args.epsilon,args.seed+i*100+j,16,args.points)
        except ValueError as exc:
            skips.append({"pair":[i,j],"reason":str(exc)}); continue
        if len(pairs.truth)<16:
            skips.append({"pair":[i,j],"reason":"fewer than 16 reference IDs"}); continue
        if i not in cache: cache[i]=features(colors[i],model,device)
        if j not in cache: cache[j]=features(colors[j],model,device)
        if device.type=="cuda": torch.cuda.synchronize()
        t=perf_counter()
        fa,fb=sample(cache[i],pairs.source_xy),sample(cache[j],pairs.target_xy)
        candidates={}
        for name,layer in [("baseline","layer2"),("shallow","layer1"),("deep","layer3"),("color","color")]:
            p,margin,scores=match(fa[layer],fb[layer]); candidates[name]=(p,margin)
            if name=="baseline": base_scores=scores; base_margin=margin
        p,margin,_=match(F.normalize(torch.cat([fa["layer1"],fa["layer2"],fa["layer3"]],dim=1),dim=1),
                         F.normalize(torch.cat([fb["layer1"],fb["layer2"],fb["layer3"]],dim=1),dim=1))
        candidates["multiscale"]=(p,margin)
        if device.type=="cuda": torch.cuda.synchronize()
        match_ms=(perf_counter()-t)*1000
        rows,choices=evaluate_candidates(pairs,candidates,args.epsilon)
        # Greedy bijection as a separate baseline (not eligible for confidence/selector).
        bij=greedy_bijection(base_scores)
        bij_rows,_=evaluate_candidates(pairs,{"baseline": (bij,base_margin)},args.epsilon)
        rows["greedy_bijection"]=bij_rows["baseline"]
        for name,row in rows.items():
            raw.append({"i":i,"j":j,"method":name,**row})
        summary.append({"i":i,"j":j,"max_reference_residual":float(pairs.reference_residual.max()),
                        "match_ms":match_ms,"choices":choices,
                        "selected_accuracy":{s:rows[c]["accuracy"] for s,c in choices.items()}})
        print(f"{i}->{j}: {len(pairs.truth)} IDs, baseline {rows['baseline']['accuracy']:.3f}, combined {rows[choices['combined']]['accuracy']:.3f}",flush=True)
        # Keep only latest two maps, bounding GPU memory.
        cache={idx:cache[idx] for idx in (i,j)}
    if not raw: raise RuntimeError(f"No valid frame pairs: {skips}")
    means={s:float(np.mean([row["selected_accuracy"][s] for row in summary])) for s in summary[0]["choices"]}
    report={"dataset":args.dataset,"device":str(device),"torch":torch.__version__,"torchvision":torchvision.__version__,
            "gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else None,"epsilon_m":args.epsilon,"seed":args.seed,
            "pairs":len(summary),"skips":skips,"selector_mean_accuracy":means,"pair_results":summary,
            "caveat":"Oracle-filtered unique reference ID subset. Redwood is rendered indoor data; Fountain has estimated poses. Not general real-world registration or a novelty claim."}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"report.json").write_text(json.dumps(report,indent=2))
    with (args.output/"candidates.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(raw[0]));writer.writeheader();writer.writerows(raw)
    print(json.dumps({k:v for k,v in report.items() if k not in ("pair_results","skips")},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["redwood","fountain"],default="redwood")
    p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--epsilon",type=float,default=0.03)
    p.add_argument("--points",type=int,default=128)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--max-pairs",type=int,default=0)
    args = p.parse_args()
    if args.points < 16 or args.seed < 0 or args.max_pairs < 0:
        p.error("Use at least 16 points and a nonnegative seed and pair limit")
    if not np.isfinite(args.epsilon) or args.epsilon < 0:
        p.error("epsilon must be finite and nonnegative")
    args.data = args.data or Path("data") / args.dataset
    args.output = args.output or Path("results") / f"{args.dataset}_pilot"
    run(args)

if __name__=="__main__": main()

