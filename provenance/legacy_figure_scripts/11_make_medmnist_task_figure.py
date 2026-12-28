#!/usr/bin/env python
from __future__ import annotations
import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import medmnist
from medmnist import INFO

TASKS = [
    ("pneumoniamnist","PneumoniaMNIST","chest X-ray",2),
    ("octmnist","OCTMNIST","retinal OCT",4),
    ("bloodmnist","BloodMNIST","blood-cell microscopy",8),
    ("tissuemnist","TissueMNIST","kidney-cortex microscopy",8),
    ("pathmnist","PathMNIST","colorectal pathology",9),
    ("organamnist","OrganAMNIST","axial abdominal CT",11),
]

def parse_indices(text):
    if not text: return {}
    out={}
    for item in text.split(","):
        k,v=item.split("=",1); out[k.strip()]=int(v)
    return out

def load_split(flag, root, split, download):
    cls=getattr(medmnist, INFO[flag]["python_class"])
    ds=cls(split=split, root=str(root), download=download, size=28)
    return np.asarray(ds.imgs), np.asarray(ds.labels).reshape(-1)

def rec709_gray(arr):
    x=arr.astype(np.float32)
    if x.max()>1.5: x/=255.0
    if x.ndim==2: return np.clip(x,0,1)
    if x.shape[-1]==1: return np.clip(x[...,0],0,1)
    return np.clip(0.2126*x[...,0]+0.7152*x[...,1]+0.0722*x[...,2],0,1)

def representative_order(imgs):
    feats=[]
    for im in imgs:
        g=rec709_gray(im)
        gx=np.diff(g,axis=1,append=g[:,-1:])
        gy=np.diff(g,axis=0,append=g[-1:,:])
        grad=np.sqrt(gx*gx+gy*gy).mean()
        c0,c1=g.shape[0]//4,3*g.shape[0]//4
        d0,d1=g.shape[1]//4,3*g.shape[1]//4
        feats.append([g.mean(),g.std(),grad,g[c0:c1,d0:d1].mean()])
    F=np.asarray(feats,float)
    med=np.median(F,axis=0)
    mad=np.median(np.abs(F-med),axis=0); mad[mad<1e-8]=1.0
    Z=(F-med)/(1.4826*mad)
    dist=np.sqrt(np.sum(Z*Z,axis=1))
    lo,hi=np.quantile(F[:,0],[0.025,0.975])
    dist[(F[:,0]<lo)|(F[:,0]>hi)]=np.inf
    return np.argsort(dist)

def source_display(im):
    x=im.astype(np.float32)
    if x.max()>1.5: x/=255.0
    if x.ndim==3 and x.shape[-1]==1: x=x[...,0]
    return np.clip(x,0,1)

def save_thumb(im,out,view,pixels):
    if view=="model":
        x=rec709_gray(im); a=(x*255+.5).astype(np.uint8); pil=Image.fromarray(a,"L")
    else:
        x=source_display(im); a=(x*255+.5).astype(np.uint8)
        pil=Image.fromarray(a,"L" if x.ndim==2 else "RGB")
    pil=pil.resize((pixels,pixels), Image.Resampling.BICUBIC)
    out.parent.mkdir(parents=True,exist_ok=True); pil.save(out,optimize=True)

def candidate_sheet(records,out_pdf,n):
    fig,axes=plt.subplots(len(records),n,figsize=(1.22*n,1.30*len(records)),constrained_layout=True)
    for r,rec in enumerate(records):
        for c,idx in enumerate(rec["order"][:n]):
            ax=axes[r,c]; im=source_display(rec["imgs"][idx])
            ax.imshow(im,cmap="gray" if im.ndim==2 else None,interpolation="bicubic")
            ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"idx {idx}",fontsize=7)
            if c==0: ax.set_ylabel(rec["name"],fontsize=8,fontweight="bold")
            for s in ax.spines.values(): s.set_linewidth(.45); s.set_edgecolor("0.45")
    fig.savefig(out_pdf,bbox_inches="tight",pad_inches=.04); plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default="data/medmnist")
    ap.add_argument("--split",default="train",choices=["train","val","test"])
    ap.add_argument("--outdir",default="paper_assets/medmnist_tasks")
    ap.add_argument("--download",action="store_true")
    ap.add_argument("--view",default="source",choices=["source","model"])
    ap.add_argument("--indices",default=None)
    ap.add_argument("--candidates",action="store_true")
    ap.add_argument("--n-candidates",type=int,default=10)
    ap.add_argument("--pixels",type=int,default=672)
    args=ap.parse_args()

    root=Path(args.root); outdir=Path(args.outdir); overrides=parse_indices(args.indices)
    records=[]; rows=[]
    for flag,name,modality,nc in TASKS:
        imgs,labels=load_split(flag,root,args.split,args.download)
        order=representative_order(imgs); idx=overrides.get(flag,int(order[0]))
        save_thumb(imgs[idx],outdir/f"{flag}.png",args.view,args.pixels)
        records.append({"flag":flag,"name":name,"imgs":imgs,"order":order})
        rows.append([flag,name,modality,nc,args.split,idx,int(labels[idx]),args.view])

    outdir.mkdir(parents=True,exist_ok=True)
    with (outdir/"fig_medmnist_tasks_selection.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["dataset_flag","dataset_name","modality","n_classes","source_split","source_index","label","display_view"]); w.writerows(rows)
    if args.candidates: candidate_sheet(records,outdir/"fig_medmnist_candidates.pdf",args.n_candidates)

    print("Selected publication thumbnails")
    for r in rows: print(f"{r[0]:16s} split={r[4]:5s} index={r[5]:5d} label={r[6]:2d}")
    print(f"Output folder: {outdir}")
    print("No AI enhancement; bicubic interpolation only.")

if __name__=="__main__":
    main()
