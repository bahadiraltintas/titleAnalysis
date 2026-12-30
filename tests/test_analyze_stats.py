import copy
import logging
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tools import analyze_stats as s
from tools import extract_features as f


class StatisticsTests(unittest.TestCase):
    def setUp(self):
        self.cfg=yaml.safe_load(Path("config.yaml").read_text())
        self.cfg["analysis"]["rarefaction"]["replicates"]=5
        self.cfg["analysis"]["min_field_year_n"]=3
        self.cfg["breakpoints"]["min_field_total_n"]=10
        self.cfg["analysis"]["min_ngram_total_count"]=2
        self.log=logging.getLogger("stats-test")

    def data(self, titles, years=None, classified=True):
        n=len(titles)
        frame=pd.DataFrame({"id":[f"W{i}" for i in range(n)],"title":titles,
                            "group":["all_en"]*n,"year":years or [2023]*n,
                            "domain_id":["D1" if classified else ""]*n,
                            "domain_name":["Physical Sciences" if classified else ""]*n,
                            "field_id":["F1" if classified else ""]*n,
                            "field_name":["Engineering" if classified else ""]*n,
                            "subfield_id":["S1" if classified else ""]*n,
                            "subfield_name":["Engineering Education" if classified else ""]*n})
        return f.run(frame,self.cfg,self.log)

    def test_exact_diversity(self):
        m=s.diversity_metrics([2,2])
        self.assertAlmostEqual(m["shannon_entropy_bits"],1)
        self.assertAlmostEqual(m["hhi"],.5)
        self.assertAlmostEqual(m["unique_ngram_share"],.5)
        self.assertAlmostEqual(m["top_10_share"],1)
        self.assertTrue(math.isnan(s.diversity_metrics([])["hhi"]))
        self.assertEqual(s.diversity_metrics([8])["hhi"],1)

    def test_rarefaction_reproducible(self):
        values=["a"]*5+["b"]*3+["c"]*2
        a=s.rarefy(values,5,20,np.random.default_rng(42))
        b=s.rarefy(values,5,20,np.random.default_rng(42))
        np.testing.assert_array_equal(a,b)
        self.assertTrue((a[1]>=0).all())
        full=s.rarefy(values,10,20,np.random.default_rng(42))
        np.testing.assert_array_equal(full[1],np.zeros(4))

    def test_paired_rarefaction_identical_sides(self):
        values=["a","b","b","c","d","d","a"]
        mean,sd=s.paired_rarefy(values,values,4,20,np.random.default_rng(1))
        np.testing.assert_allclose(mean[2],0)
        np.testing.assert_allclose(sd[2],0)

    def test_two_distinct_denominators(self):
        w,_,names=self.data(["Beyond X: A","Other: B","No colon","Plain title"])
        scope=s._scope("all_en","overall","all","All articles")
        y,r=s.annual_metrics(scope,w,names,self.cfg)
        self.assertEqual(y[0]["colon_rate"],.5)
        self.assertEqual(y[0]["tpl_beyond_colon"],.25)
        self.assertEqual(y[0]["tpl_beyond_colon_conditional"],.5)
        rates=[x for x in r if x["template"]=="beyond_colon"]
        self.assertEqual([x["rate_per_1k"] for x in rates],[250,500])

    def test_empty_denominator_is_nan(self):
        w,_,names=self.data(["No colon","Another title"])
        scope=s._scope("all_en","overall","all","All articles")
        y,r=s.annual_metrics(scope,w,names,self.cfg)
        self.assertEqual(y[0]["colon_rate"],0)
        self.assertTrue(math.isnan(y[0]["tpl_beyond_colon_conditional"]))

    def test_true_log_odds(self):
        expected=math.log((8.5/2.5)/(2.5/8.5))
        self.assertAlmostEqual(s._log_odds(2,10,8,10),expected)
        self.assertTrue(math.isnan(s._log_odds(0,0,1,5)))
        self.assertTrue(math.isnan(s._log_odds(0,10,0,30)))

    def test_fixed_cutoff_and_exact_marker_counts(self):
        w,markers,names=self.data(["Navigating navigating: Plain","Beyond X: Plain",
                                    "Plain: Navigating","Beyond Y: Navigating"],[2022,2022,2023,2024])
        scope=s._scope("all_en","overall","all","All articles")
        m,t=s.period_comparisons(scope,w,markers,names,2023)
        rec=next(x for x in m if x["segment"]=="pre_colon" and x["marker"]=="navigating")
        self.assertEqual((rec["pre_count"],rec["post_count"]),(2,0))
        self.assertEqual(rec["cut_year"],2023)
        self.assertTrue(all(x["cut_year"]==2023 for x in t))

    def test_rarefaction_size_and_threshold_not_used_for_diversity(self):
        w,_,_=self.data(["Beyond A: X","New A: Y","Beyond B: Z","Beyond C: X","Rare D: Y"],
                        [2022,2022,2023,2023,2023])
        scope=s._scope("all_en","overall","all","All articles")
        rows=s.opening_diversity(scope,w,self.cfg)
        a=[x for x in rows if x["ngram_size"]==1]
        self.assertEqual([x["rarefaction_n"] for x in a],[2,2])
        old=[x["shannon_entropy_bits"] for x in a]
        self.cfg["analysis"]["min_ngram_total_count"]=1000
        self.assertEqual(s.opening_frequency(scope,w,self.cfg),[])
        self.assertEqual(old,[x["shannon_entropy_bits"] for x in s.opening_diversity(scope,w,self.cfg) if x["ngram_size"]==1])

    def test_paired_eligibility_excludes_unmatched_short_side(self):
        w,_,_=self.data(["Beyond A: X Y","New A: X","Beyond B: Z Y","X without colon"])
        scope=s._scope("all_en","overall","all","All articles")
        rows=s.paired_diversity(scope,w,self.cfg)
        self.assertEqual(next(x["paired_n"] for x in rows if x["ngram_size"]==2),2)
        self.assertEqual(next(x["paired_n"] for x in rows if x["ngram_size"]==1),3)

    def test_its_recovers_level_and_slope_with_missing_calendar_year(self):
        years=np.array([2018,2019,2021,2022,2023,2024,2026])
        t=years-2023
        values=4+2*t+3*(years>=2023)+1.5*np.maximum(t,0)
        fit=s.fit_its_ols(years,values,2023,self.cfg)
        self.assertAlmostEqual(fit["pre_slope"],2)
        self.assertAlmostEqual(fit["level_jump"],3)
        self.assertAlmostEqual(fit["slope_change"],1.5)
        self.assertEqual(fit["residual_df"],3)

    def test_its_rejects_short_or_constant_series(self):
        self.assertIsNone(s.fit_its_ols([2021,2022,2023,2024],[1,2,3,4],2023,self.cfg))
        self.assertIsNone(s.fit_its_ols(list(range(2018,2027)),[1]*9,2023,self.cfg))

    def test_small_field_not_eligible_for_models(self):
        w,_,names=self.data(["Beyond A: B","Other: C"],[2022,2023])
        scope,data=next((key,x) for key,x in s.scopes(w,self.cfg) if key["level"]=="field")
        rows,_=s.annual_metrics(scope,data,names,self.cfg)
        self.assertEqual([x["eligible_for_models"] for x in rows],[0,0])

    def test_missing_classification_retained_in_overall(self):
        w,_,_=self.data(["Beyond A: B","Plain"],classified=False)
        self.assertEqual(len(list(s.scopes(w,self.cfg))),1)
        rows=s.classification_coverage(w,self.cfg)
        self.assertEqual(next(x["missing_n"] for x in rows if x["level"]=="field"),2)

    def test_validation_rejects_inconsistent_eligibility(self):
        w,markers,names=self.data(["Beyond A: B"])
        w.loc[0,"pre_eligible_1gram"]=0
        with self.assertRaises(ValueError):
            s.validate_inputs(w,markers,names,self.cfg)

    def test_marker_annual(self):
        w,markers,_=self.data(["Navigating navigating: Plain","Plain: Navigating"])
        scope=s._scope("all_en","overall","all","All articles")
        row=next(x for x in s.marker_annual(scope,w,markers) if x["marker"]=="navigating" and x["segment"]=="pre_colon")
        self.assertEqual((row["token_count"],row["token_n"],row["title_count"],row["title_n"]),(2,3,1,2))

    def test_full_analysis_and_sensitivity(self):
        titles,years=[],[]
        for year in range(2018,2027):
            for i in range(8):
                titles.append("Beyond traditional learning: Evidence from schools" if i <= year-2018 else
                              "A different approach: Findings from classrooms" if i%2 else "Plain title")
                years.append(year)
        w,markers,names=self.data(titles,years)
        with tempfile.TemporaryDirectory() as d:
            y,m,t=s.run(w,markers,names,self.cfg,d,self.log)
            root=Path(d)
            self.assertEqual(len(y),9)
            self.assertEqual(int(y.n.sum()),72)
            self.assertTrue(t.cut_year.eq(2023).all())
            self.assertTrue(m.cut_year.eq(2023).all())
            for name in ("opening_diversity.csv","paired_opening_diversity.csv","opening_frequency.csv",
                         "its_results.csv","auto_breakpoints.csv","classification_coverage.csv",
                         "field_yearly_metrics.csv","marker_yearly_rates.csv"):
                self.assertTrue((root/name).is_file(),name)
            other=pd.read_csv(root/"sensitivity/exclude_2026/yearly_metrics.csv")
            self.assertNotIn(2026,other.year.tolist())
            self.assertEqual(int(other.n.sum()),64)


if __name__=="__main__":
    unittest.main()
