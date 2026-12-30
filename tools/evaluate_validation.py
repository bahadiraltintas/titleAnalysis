"""Evaluate annotations for the current blinded sample only."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from . import fetch_openalex

def binary_metrics(pred, ref, weight):
    p=pd.to_numeric(pred,errors="coerce"); r=pd.to_numeric(ref,errors="coerce")
    keep=p.isin([0,1])&r.isin([0,1])
    p=p[keep]; r=r[keep]; w=weight[keep]
    tp=float(w[(p==1)&(r==1)].sum()); tn=float(w[(p==0)&(r==0)].sum())
    fp=float(w[(p==1)&(r==0)].sum()); fn=float(w[(p==0)&(r==1)].sum())
    def div(a,b): return a/b if b else np.nan
    total=tp+tn+fp+fn; acc=div(tp+tn,total)
    expected=div((tp+fp)*(tp+fn)+(tn+fn)*(tn+fp),total*total)
    return dict(n=int(keep.sum()),tp=tp,tn=tn,fp=fp,fn=fn,accuracy=acc,
                precision=div(tp,tp+fp),recall=div(tp,tp+fn),specificity=div(tn,tn+fp),
                f1=div(2*tp,2*tp+fp+fn),kappa=div(acc-expected,1-expected))

def run(blind,audit,cfg,out,handoff_root=None):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    state={"status":"awaiting_annotations","note":"No contextual labels are fabricated. Only the current sample response is evaluated."}
    # Independent deterministic checks from literal title and configured regular expressions.
    import re
    a=audit.reset_index(drop=True); b=blind.reset_index(drop=True)
    if not a.validation_id.equals(b.validation_id): raise ValueError("Validation IDs disagree.")
    expected=b.title.map(lambda t:hashlib.sha256(t.encode()).hexdigest())
    if not expected.equals(a.title_sha256): raise ValueError("Title hashes disagree.")
    checks=[]
    colon=b.title.str.contains(":",regex=False)
    for label,pred,ref in [("literal_colon",a.has_colon,colon.astype(int))]:
        checks.append(dict(endpoint=label,**binary_metrics(pred,ref,pd.Series(1.,index=a.index))))
    template_matches=[]
    for name,pattern in cfg["features"]["regex_templates"].items():
        if name=="has_colon":continue
        ref=b.title.map(lambda t:int(bool(re.search(pattern,t.split(":",1)[0]+(":" if ":" in t else ""),re.I))))
        checks.append(dict(endpoint=name,**binary_metrics(a["tpl_"+name],ref,pd.Series(1.,index=a.index))))
        template_matches.append(a["tpl_"+name].astype(int).eq(ref))
    if template_matches: checks.append(dict(endpoint="exact_template_set",n=len(a),accuracy=float(pd.concat(template_matches,axis=1).all(axis=1).mean())))
    for side,col in [(0,"pre_colon_text"),(1,"post_colon_text")]:
        ref=b.title.map(lambda t:t.split(":",1)[side].strip() if ":" in t else "")
        actual=a[col].fillna("").astype(str)
        checks.append(dict(endpoint=col,n=len(b),accuracy=float(actual.eq(ref).mean())))
    pd.DataFrame(checks).to_csv(out/"deterministic_checks.csv",index=False)
    labels=None
    if handoff_root is not None:
        from . import llm_handoff
        labels, _, returned_state=llm_handoff.load_response(b,cfg,handoff_root)
        if returned_state is not None:
            state=returned_state
    if labels is not None:
        rows=[]
        for weighting,w in [("unweighted",pd.Series(1.,index=a.index)),("weighted",a.sampling_weight.astype(float))]:
            pairs=[("literal_colon",a.has_colon,labels.manual_has_ascii_colon),
                   ("initial_ing",a.starts_with_gerund,labels.manual_opening_ing_verb)]
            for name in cfg["features"]["regex_templates"]:
                if name=="has_colon":continue
                ref=labels.manual_template_labels.map(lambda t: np.nan if t in {"U","NA",""} else int(name in re.split(r"[;,|+\s]+",t)))
                pairs.append((name,a["tpl_"+name],ref))
            for endpoint,pred,ref in pairs:
                rows.append(dict(endpoint=endpoint,weighting=weighting,**binary_metrics(pred,ref,w)))
        pd.DataFrame(rows).to_csv(out/"agreement.csv",index=False)
        exact_rows=[]
        for col in ("pre_colon_text","post_colon_text"):
            ref=labels["manual_"+col]
            pred=a[col].fillna("").astype(str)
            pred=pred.mask(pred.eq(""),"NA")
            valid=~ref.isin(["","U"])
            exact_rows.append({"endpoint":col,"n":int(valid.sum()),
                               "exact_matches":int(pred[valid].eq(ref[valid]).sum())})
        valid=~labels.manual_template_labels.isin(["U","NA",""])
        template_codes=[n for n in cfg["features"]["regex_templates"] if n!="has_colon"]
        expected=[set(n for n in template_codes if int(a.loc[i,"tpl_"+n])==1) for i in a.index]
        annotations=[set(re.split(r"[;,|+\s]+",x)) if x!="NONE" else set() for x in labels.manual_template_labels]
        exact_rows.append({"endpoint":"exact_template_set","n":int(valid.sum()),
                           "exact_matches":sum(expected[i]==annotations[i] for i in a.index if valid[i])})
        pd.DataFrame(exact_rows).to_csv(out/"annotation_exact_matches.csv",index=False)
        bounds=[]
        for period,g in [("overall",a),*a.groupby("period")]:
            idx=g.index; w=g.sampling_weight.astype(float)
            ref=labels.loc[idx,"manual_first_colon_is_subtitle_separator"]
            colon_weight=float(w[g.has_colon.astype(int).eq(1)].sum())
            bounds.append(dict(period=period,lower=float(w[ref.eq("1")].sum()/w.sum()),
                               upper=float(w[ref.isin(["1","U"])].sum()/w.sum()),
                               nonseparator_lower=float(w[ref.eq("0")].sum()/colon_weight) if colon_weight else np.nan,
                               nonseparator_upper=float(w[ref.isin(["0","U"])].sum()/colon_weight) if colon_weight else np.nan))
        pd.DataFrame(bounds).to_csv(out/"subtitle_bounds.csv",index=False)
    # Do not let stale agreement files be mistaken for a fresh completed audit.
    if state["status"]!="completed":
        for name in ("agreement.csv","subtitle_bounds.csv","annotation_exact_matches.csv"): (out/name).unlink(missing_ok=True)
    fetch_openalex.write_json(out/"validation_evaluation_manifest.json",state)
    return state
