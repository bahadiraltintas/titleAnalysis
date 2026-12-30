"""Regenerate the five article figure contents from analysis tables (PNG)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import fetch_openalex

def run(cfg,root,logger=None):
    root=Path(root); out=Path(cfg["study"]["figures_dir"])/"manuscript";out.mkdir(parents=True,exist_ok=True)
    a=pd.read_csv(root/"inference/annual_inference.csv")
    p=pd.read_csv(root/"inference/period_contrasts.csv")
    d=pd.read_csv(root/"opening_diversity.csv")
    a=a[a.corpus.eq("all_records")]
    p=p[p.corpus.eq("all_records") & ~p.sensitivity_excluded]
    d=d[d.level.eq("overall") & d.segment.eq("pre_colon")]
    cut=cfg["study"]["intervention_year"]; files=[]
    def save(fig,name):
        fig.tight_layout(); target=out/(name+".png")
        fig.savefig(target,dpi=cfg["plotting"]["dpi"],bbox_inches="tight",facecolor="white")
        plt.close(fig); files.append(target.name)
    def series(ax,endpoint,label,scale=1000):
        t=a[a.endpoint.eq(endpoint)].sort_values("year")
        ax.plot(t.year,t.point*scale,"o-",label=label)
        if len(t): ax.fill_between(t.year,t.ci_low*scale,t.ci_high*scale,alpha=.13)
    def finish(ax,ylabel):
        ax.axvline(cut-.5,color=".6",ls="--",lw=1);ax.set(xlabel="Publication year",ylabel=ylabel)
        ax.legend(fontsize=8,loc="best");ax.grid(axis="y",alpha=.2)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    series(axs[0],"colon_rate","Literal colon",100);series(axs[0],"diagnostic_screened_colon_rate","Screened",100);finish(axs[0],"Titles (%)")
    for k in ["named_template_rate_all"]:series(axs[1],k,"Any named template")
    finish(axs[1],"Per 1,000 titles");save(fig,"colon_trends")
    fig,ax=plt.subplots(figsize=(8,5))
    for k,t in d.groupby("ngram_size"):
        t=t.sort_values("year");ax.plot(t.year,t.rarefied_shannon_entropy_bits,"o-",label=f"{k}-gram")
    finish(ax,"Rarefied Shannon entropy (bits)");save(fig,"opening_entropy")
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for k in (2,3):series(axs[0],f"pre_{k}gram_collision",f"{k}-gram")
    finish(axs[0],"Matches per 1,000 pairs")
    for k in range(1,5):
        t=p[p.endpoint.eq(f"pre_{k}gram_collision")]
        if len(t):
            r=t.iloc[0];x=r.change*1000
            if np.isfinite(r.ci_low+r.ci_high):axs[1].errorbar(x,k,xerr=[[max(0,x-r.ci_low*1000)],[max(0,r.ci_high*1000-x)]],fmt="o")
            else:axs[1].plot(x,k,"x")
    axs[1].axvline(0,color=".6",ls="--");axs[1].set(xlabel="Later − earlier (per 1,000 pairs)",yticks=range(1,5),ylabel="Opening length")
    save(fig,"opening_collision")
    fig,axs=plt.subplots(1,3,figsize=(11,4))
    for k,ax in enumerate(axs,1):
        series(ax,f"paired_pre_{k}gram_collision","Pre-colon");series(ax,f"paired_post_{k}gram_collision","Post-colon")
        ax.set_title(f"{k}-gram");finish(ax,"Matches per 1,000 pairs")
    save(fig,"paired_collision")
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for name,label in [("beyond","Beyond"),("from_to","From … to …"),("exploring","Exploring")]:
        for ax,den in zip(axs,["all","colon"]):series(ax,f"{name}_colon_rate_{den}",label)
    finish(axs[0],"Per 1,000 titles");finish(axs[1],"Per 1,000 colon titles");save(fig,"template_trends")
    fetch_openalex.write_json(out/"manuscript_figure_manifest.json",{"files":files,"note":"Reusable publication-figure layouts from current corpus outcomes."})
    return out
