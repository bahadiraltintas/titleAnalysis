"""Invented demonstration titles and expected labels, never research records."""
import pandas as pd

from tools import build_validation_sample, extract_features


def synthetic_annotations(cfg):
    cases=[
        ("Beyond classroom routines: A pilot study","beyond_colon","0","1"),
        ("Exploring classroom routines: A pilot study","exploring_colon","1","1"),
        ("Navigating classroom routines: A pilot study","navigating_colon","1","1"),
        ("Classroom routines in a pilot study","NONE","0","NA"),
        ("Ratio 2:1 in a pilot study","NONE","0","0"),
    ]
    expected={t:(code,ing,subtitle) for t,code,ing,subtitle in cases}
    rows=[dict(id=f"SYNTHETIC-{i}",group="all_en",year=2022 if i%2 else 2023,title=t,
               field_name="Example",field_id="F1",subfield_name="Example",subfield_id="SF1")
          for i,(t,*_) in enumerate(cases)]
    work,_,_=extract_features.run(pd.DataFrame(rows),cfg)
    blind,audit,_=build_validation_sample.build_stratified_sample(work,cfg)
    labels=blind.copy()
    for i,t in labels.title.items():
        code,ing,subtitle=expected[t];pre,sep,post=t.partition(":")
        vals={"manual_has_ascii_colon":str(int(bool(sep))),"manual_first_colon_is_subtitle_separator":subtitle,
              "manual_pre_colon_text":pre.strip() if sep and pre.strip() else "NA",
              "manual_post_colon_text":post.strip() if sep and post.strip() else "NA",
              "manual_template_labels":code,"manual_opening_ing_verb":ing,"manual_notes":"Synthetic software test fixture"}
        for k,v in vals.items(): labels.loc[i,k]=v
    return labels,audit
