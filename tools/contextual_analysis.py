"""Regenerate annual outcome context; attach optional documentary source inventory without inventing adoption data."""
from pathlib import Path
import shutil
import pandas as pd
from . import fetch_openalex

def run(cfg,root):
    root=Path(root); out=root/"llm_context";out.mkdir(parents=True,exist_ok=True)
    ref=Path(cfg.get("context",{}).get("source_dir") or "__missing__")
    copied=[]
    for name in ("README.md","chatgpt_usage_snapshots.csv","literature_evidence.csv","llm_chronology.csv","source_manifest.json"):
        if (ref/name).is_file(): shutil.copyfile(ref/name,out/name);copied.append(name)
        elif (out/name).is_file(): (out/name).unlink()
    a=pd.read_csv(root/"inference/annual_inference.csv")
    endpoints=["colon_rate","named_template_rate_all","pre_2gram_collision","pre_3gram_collision",
               "beyond_colon_rate_colon","from_to_colon_rate_colon","exploring_colon_rate_colon"]
    p=a[a.corpus.eq("all_records")].pivot(index="year",columns="endpoint",values="point")
    p.reindex(columns=endpoints).to_csv(out/"annual_title_context.csv")
    fetch_openalex.write_json(out/"context_manifest.json",{"source_files":copied,"note":"Optional dated contextual inventory, not live adoption estimates; no interpolation, regression, or causal analysis."})
    return out
