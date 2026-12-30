import copy
import hashlib
import json
import logging
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tools import build_validation_sample as v
from tools import extract_features as f


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.cfg=yaml.safe_load(Path("config.yaml").read_text())
        self.cfg["validation"]["per_stratum"]=3
        self.log=logging.getLogger("validation-test")
        titles=["Beyond traditional learning: Evidence",
                "Navigating research: Evidence","From theory to practice: Evidence",
                "Other title: Evidence","No colon here","Using tools: Evidence",
                "Ratio 2:1 in solution","https://example.org: Evidence",
                ": empty prefix","Title:","?"]
        rows=[]
        for year in (2022,2023,2026):
            for j,title in enumerate(titles):
                for i in range(6 if j<5 else 2):
                    rows.append({"id":f"W{year}{j:02d}{i:02d}","group":"all_en",
                                 "year":year,"title":title,
                                 "field_name":"Education","field_id":"F1",
                                 "subfield_name":"Education Research","subfield_id":"SF1"})
        self.work,_,_=f.run(pd.DataFrame(rows),self.cfg,self.log)

    def test_blind_columns_no_leakage(self):
        blind,audit,summary=v.build_stratified_sample(self.work,self.cfg)
        self.assertEqual(blind.columns.tolist(),v.BLIND_COLUMNS)
        self.assertTrue((blind[v.MANUAL_COLUMNS]=="").all().all())
        self.assertTrue(blind.validation_id.is_unique)
        self.assertEqual(blind.validation_id.tolist(),audit.validation_id.tolist())
        for col in ("id","year","period","field_name","stratum","tpl_beyond_colon"):
            self.assertNotIn(col,blind)
            self.assertIn(col,audit)
        self.assertEqual(len(blind),int(summary.sample_n.sum()))

    def test_reproducible_and_input_order_independent(self):
        first=v.build_stratified_sample(self.work,self.cfg)
        shuffled=self.work.sample(frac=1,random_state=99)
        second=v.build_stratified_sample(shuffled,self.cfg)
        for a,b in zip(first,second):
            pd.testing.assert_frame_equal(a,b)

    def test_seed_changes_sample_selection(self):
        _,a,_=v.build_stratified_sample(self.work,self.cfg,seed=42)
        _,b,_=v.build_stratified_sample(self.work,self.cfg,seed=43)
        self.assertNotEqual(set(a.id),set(b.id))

    def test_stratified_counts_and_inclusion_weights(self):
        _,audit,summary=v.build_stratified_sample(self.work,self.cfg)
        self.assertTrue(summary.sample_n.le(3).all())
        self.assertTrue(summary.sample_n.le(summary.population_n).all())
        self.assertEqual(int(summary.population_n.sum()),len(self.work))
        self.assertEqual(len(audit),int(summary.sample_n.sum()))
        self.assertTrue(audit.id.is_unique)
        self.assertAlmostEqual(audit.sampling_weight.sum(),len(self.work))
        np.testing.assert_allclose(audit.inclusion_probability,1/audit.sampling_weight)
        small=summary[summary.population_n<3]
        self.assertTrue(small.population_n.eq(small.sample_n).all())

    def test_rare_named_and_negative_and_edge_strata_retained(self):
        _,audit,summary=v.build_stratified_sample(self.work,self.cfg)
        self.assertIn("named:beyond_colon",summary.template_stratum.tolist())
        self.assertIn("named:navigating_colon",summary.template_stratum.tolist())
        self.assertIn("colon_only",summary.template_stratum.tolist())
        self.assertIn("no_colon",summary.template_stratum.tolist())
        self.assertIn("edge_case",summary.colon_diagnostic_stratum.tolist())
        self.assertIn("unclassified",summary.gerund_stratum.tolist())
        self.assertEqual(set(audit.period),{"pre","post"})
        self.assertTrue(audit.loc[audit.year>=2023,"period"].eq("post").all())
        self.assertTrue(audit.loc[audit.year<2023,"period"].eq("pre").all())

    def test_multiple_template_hits_partition_once(self):
        w=self.work.copy()
        i=w.index[w.tpl_beyond_colon.eq(1)][0]
        w.loc[i,"tpl_navigating_colon"]=1
        data,*_=v.prepare_strata(w,self.cfg)
        selected=data[data.id.eq(w.loc[i,"id"])].iloc[0]
        self.assertEqual(selected.template_stratum,"named:beyond_colon+navigating_colon")
        self.assertEqual(len(data),len(w))

    def test_audit_hash_and_original_metadata(self):
        blind,audit,_=v.build_stratified_sample(self.work,self.cfg)
        source=self.work.set_index("id")
        for (_,b),(_,a) in zip(blind.iterrows(),audit.iterrows()):
            self.assertEqual(b.title,source.loc[a.id,"title"])
            self.assertEqual(a.title_sha256,hashlib.sha256(b.title.encode()).hexdigest())
            self.assertEqual(a.year,source.loc[a.id,"year"])

    def test_reject_duplicate_ids(self):
        w=pd.concat([self.work,self.work.iloc[:1]])
        with self.assertRaisesRegex(ValueError,"unique work IDs"):
            v.build_stratified_sample(w,self.cfg)

    def test_invalid_binary_indicator_rejected(self):
        w=self.work.copy()
        w["starts_with_gerund"]=w["starts_with_gerund"].astype(object)
        w.loc[0,"starts_with_gerund"]="invalid"
        with self.assertRaisesRegex(ValueError,"binary indicator"):
            v.prepare_strata(w,self.cfg)

    def test_reject_unblinded_or_zero_size(self):
        bad=copy.deepcopy(self.cfg)
        bad["validation"]["blind"]=False
        with self.assertRaises(ValueError):
            v.build_stratified_sample(self.work,bad)
        with self.assertRaises(ValueError):
            v.build_stratified_sample(self.work,self.cfg,per_stratum=0)

    def test_csv_roundtrip_missing_flags(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"features.csv.gz"
            self.work.to_csv(p,index=False)
            read=pd.read_csv(p,keep_default_na=False)
            a=v.build_stratified_sample(self.work,self.cfg)[0]
            b=v.build_stratified_sample(read,self.cfg)[0]
            pd.testing.assert_frame_equal(a,b)

    def test_all_outputs_and_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"validation_sample.csv"
            blind,audit,summary=v.run(self.work,self.cfg,out,self.log)
            result=pd.read_csv(out,keep_default_na=False)
            pd.testing.assert_frame_equal(result,blind)
            for filename in ("validation_sample_audit_key.csv.gz","validation_sampling_summary.csv",
                             "validation_codebook.md","validation_sampling_manifest.json"):
                self.assertTrue((Path(d)/filename).is_file())
            manifest=json.loads((Path(d)/"validation_sampling_manifest.json").read_text())
            self.assertEqual(manifest["sample_n"],len(blind))
            self.assertEqual(manifest["population_n"],len(self.work))
            self.assertEqual(manifest["blind_sha256"],hashlib.sha256(out.read_bytes()).hexdigest())
            codebook=(Path(d)/"validation_codebook.md").read_text()
            self.assertIn("beyond_colon",codebook)
            self.assertIn("not AI detection",codebook)
            self.assertIn("sampling_weight",codebook)

    def test_empty_input_rejected(self):
        with self.assertRaises(ValueError):
            v.build_stratified_sample(self.work.iloc[:0],self.cfg)


if __name__=="__main__":
    unittest.main()
