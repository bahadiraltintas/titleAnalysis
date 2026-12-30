import copy
import logging
import unittest
from pathlib import Path

import pandas as pd
import yaml

from tools import extract_features as f


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load(Path("config.yaml").read_text())
        self.log = logging.getLogger("extract-test")

    def extract(self, titles):
        df = pd.DataFrame({"title": titles, "id": [f"W{i}" for i in range(len(titles))],
                           "year": [2023]*len(titles), "field_name": ["Education"]*len(titles),
                           "subfield_name": ["Education Research"]*len(titles)})
        work, markers, names = f.run(df, self.cfg, self.log)
        pd.testing.assert_frame_equal(work[df.columns], df)
        return work, markers, names

    def test_split_first_literal_colon(self):
        w, _, _ = self.extract(["Beyond Learning: Evidence: More Evidence"])
        self.assertEqual(w.at[0,"pre_colon_text"], "Beyond Learning")
        self.assertEqual(w.at[0,"post_colon_text"], "Evidence: More Evidence")
        self.assertEqual(w.at[0,"colon_count"], 2)

    def test_no_colon_is_not_fake_segment(self):
        w, _, _ = self.extract(["Beyond Learning Without a Subtitle"])
        self.assertEqual(w.at[0,"has_colon"], 0)
        self.assertTrue(pd.isna(w.at[0,"pre_colon_text"]))
        self.assertTrue(pd.isna(w.at[0,"pre_opening_1gram"]))
        self.assertTrue(pd.isna(w.at[0,"pre_colon_word_count"]))
        self.assertTrue(pd.isna(w.at[0,"pre_marker_count_navigating"]))
        self.assertEqual(w.at[0,"title_opening_1gram"], "beyond")
        self.assertEqual(w.at[0,"tpl_beyond_colon"], 0)

    def test_beyond_only_prefix(self):
        w, _, _ = self.extract(["BEYOND Learning: Evidence", "Evidence: Beyond Learning: More",
                               "Beyondness Learning: Evidence"])
        self.assertEqual(w["tpl_beyond_colon"].tolist(), [1,0,0])

    def test_from_to_template_cannot_cross_colon(self):
        w, _, _ = self.extract(["From Theory to Practice: Evidence", "From Theory: to Practice",
                                "Moving from Theory to Practice: Evidence"])
        self.assertEqual(w["tpl_from_to_colon"].tolist(), [1,0,0])

    def test_matched_template_does_not_count_colon(self):
        w, _, names = self.extract(["Beyond Learning: Evidence","Unusual Heading: Evidence"])
        self.assertEqual(len(names),17)
        self.assertEqual(w["matched_template_count"].tolist(),[1,0])
        self.assertEqual(w["matched_templates"].tolist(),["beyond_colon",""])
        self.assertEqual(w["has_named_template"].tolist(),[1,0])

    def test_opening_ngrams_length_and_pairs(self):
        w, _, _ = self.extract(["Beyond traditional learning: Evidence from Schools", "Beyond Learning: Evidence"])
        self.assertEqual(w.at[0,"pre_opening_3gram"],"beyond traditional learning")
        self.assertEqual(w.at[0,"post_opening_3gram"],"evidence from schools")
        self.assertEqual(w["paired_eligible_3gram"].tolist(),[1,0])
        self.assertEqual(w["paired_eligible_2gram"].tolist(),[1,0])
        self.assertTrue(pd.isna(w.at[1,"post_opening_2gram"]))
        self.assertTrue(pd.isna(w.at[0,"pre_opening_4gram"]))

    def test_empty_segments_retained_and_diagnostic(self):
        w, _, _ = self.extract([": Evidence", "Evidence:", ":"])
        self.assertEqual(w["has_colon"].tolist(),[1,1,1])
        self.assertEqual(w["colon_valid_pair"].tolist(),[0,0,0])
        self.assertEqual(w["pre_colon_word_count"].tolist(),[0,1,0])
        self.assertEqual(w["post_colon_word_count"].tolist(),[1,0,0])
        self.assertEqual(w["paired_eligible_1gram"].tolist(),[0,0,0])

    def test_fullwidth_colon_not_ascii(self):
        w, _, _ = self.extract(["Beyond Learning： Evidence"])
        self.assertEqual(w.at[0,"has_colon"],0)
        self.assertEqual(w.at[0,"tpl_has_colon"],0)
        self.assertEqual(w.at[0,"tpl_beyond_colon"],0)

    def test_unicode_and_hyphenated_tokens(self):
        self.assertEqual(f.tokenize("AI-driven O’Neill naïve ＡＩ 2.0"),
                         ["ai-driven","o'neill","naïve","ai","2","0"])
        w, _, _ = self.extract(["Beyond AI-driven learning: O’Neill’s trial"])
        self.assertEqual(w.at[0,"pre_opening_3gram"], "beyond ai-driven learning")

    def test_marker_counts_exact_and_segment_specific(self):
        w, markers, _ = self.extract(["Navigating navigating: Navigating transformative transformation",
                                      "Renavigating: An observation"])
        self.assertIn("navigating", markers)
        self.assertEqual(w.at[0,"marker_count_navigating"],3)
        self.assertEqual(w.at[0,"pre_marker_count_navigating"],2)
        self.assertEqual(w.at[0,"post_marker_count_navigating"],1)
        self.assertEqual(w.at[0,"post_marker_count_transformative"],1)
        self.assertEqual(w.at[1,"marker_count_navigating"],0)

    def test_gerund_is_suffix_heuristic(self):
        w, _, _ = self.extract(["Navigating Change: Building Knowledge","Using Technology: Evidence",
                               "King Lear: Evidence"])
        self.assertEqual(w["starts_with_gerund"].tolist(),[1,0,0])
        self.assertEqual(w.at[0,"post_starts_with_gerund"],1)
        self.assertEqual(w.at[0,"pre_surface_pattern"],"GERUND_2")

    def test_colon_diagnostic_flags(self):
        w, _, _ = self.extract(["Ratio 2:1 in chemistry","https://example.org: A source","Model: Evidence"])
        self.assertEqual(w["first_colon_between_digits"].tolist(),[1,0,0])
        self.assertEqual(w["first_colon_url_like"].tolist(),[0,1,0])
        self.assertEqual(w["first_colon_followed_by_space"].tolist(),[0,0,1])

    def test_invalid_titles_rejected(self):
        for v in (" ", None, 42):
            with self.assertRaises(ValueError):
                self.extract([v])

    def test_invalid_configuration_rejected(self):
        cfg=copy.deepcopy(self.cfg)
        cfg["features"]["paired_ngram_sizes"]=[100]
        with self.assertRaises(ValueError):
            f.run(pd.DataFrame({"title":["A: B"]}),cfg,self.log)
        cfg=copy.deepcopy(self.cfg)
        cfg["features"]["regex_templates"]["wrong"]="["
        with self.assertRaisesRegex(ValueError,"Invalid regex"):
            f.run(pd.DataFrame({"title":["A: B"]}),cfg,self.log)

    def test_original_data_order_index_and_metadata_preserved_across_chunks(self):
        df=pd.DataFrame({"id": [f"W{i}" for i in range(2003)],
                         "title": ["Beyond title: Evidence"]*2003,
                         "domain_name": ["Physical Sciences"]*2003},
                        index=[i//2 for i in range(2003)])
        out, _, _=f.run(df,self.cfg,self.log)
        pd.testing.assert_frame_equal(out[df.columns],df)
        self.assertEqual(int(out["tpl_beyond_colon"].sum()),len(df))

    def test_preexisting_feature_column_rejected(self):
        with self.assertRaisesRegex(ValueError,"already contains"):
            f.run(pd.DataFrame({"title":["A: B"],"has_colon":[0]}),self.cfg,self.log)


if __name__=="__main__":
    unittest.main()
