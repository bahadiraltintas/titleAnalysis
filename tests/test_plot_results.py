import copy
import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
import pandas as pd
import yaml
from PIL import Image

from tools import analyze_stats, extract_features, plot_results


class PlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temp.name)
        cls.cfg=yaml.safe_load(Path("config.yaml").read_text())
        cls.cfg["analysis"]["rarefaction"]["replicates"]=3
        cls.cfg["analysis"]["min_field_year_n"]=2
        cls.cfg["breakpoints"]["min_field_total_n"]=8
        cls.cfg["analysis"]["min_ngram_total_count"]=2
        cls.cfg["plotting"]["dpi"]=65
        cls.cfg["plotting"]["top_openings_limit"]=5
        cls.cfg["plotting"]["top_markers_limit"]=5
        cls.log=logging.getLogger("plot-test")
        rows=[]
        for y in range(2018,2027):
            for i in range(12):
                label="Education" if i<6 else "Engineering"
                title=("Beyond traditional learning methods: Evidence from schools" if i<=y-2018
                       else "Navigating educational systems today: Findings from practice" if i%3==0
                       else "A different research approach: Evidence from classrooms" if i%2 else "Research without colon")
                rows.append({"id":f"W{y}{i}","year":y,"group":"all_en","title":title,
                             "domain_id":"D"+label,"domain_name":label+" domain",
                             "field_id":"F"+label,"field_name":label,
                             "subfield_id":"S"+label,"subfield_name":label+" subfield"})
        work,markers,names=extract_features.run(pd.DataFrame(rows),cls.cfg,cls.log)
        cls.stats=cls.root/"outputs"
        analyze_stats.run(work,markers,names,cls.cfg,cls.stats,cls.log)
        cls.figures=cls.root/"figures"
        cls.manifest=plot_results.run(cfg=cls.cfg,stats_dir=cls.stats,out_dir=cls.figures,logger=cls.log)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_headless_backend(self):
        self.assertEqual(matplotlib.get_backend().lower(),"agg")

    def test_primary_figures_exist_png_pdf(self):
        names={x["file"] for x in self.manifest["files"]}
        for stem in ("fig_colon_trend","fig_trends","fig_opening_diversity","fig_opening_diversity_raw",
                     "fig_paired_diversity","fig_beyond_trend","fig_templates","fig_template_log_odds",
                     "fig_opening_1gram","fig_field_colon_trends","fig_subfield_colon_trends",
                     "fig_field_prefix_entropy_change","fig_classification_coverage"):
            for ext in ("png","pdf"):
                name=f"{stem}.{ext}"
                self.assertIn(name,names)
                path=self.figures/name
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size,500)
                if ext=="pdf":
                    self.assertEqual(path.read_bytes()[:4],b"%PDF")
                else:
                    with Image.open(path) as im:
                        self.assertEqual(im.format,"PNG")
                        self.assertGreater(im.width,100)

    def test_sensitivity_outputs_separate(self):
        directory=self.figures/"sensitivity/exclude_2026"
        self.assertTrue((directory/"fig_beyond_trend.pdf").is_file())
        manifest=json.loads((directory/"figure_manifest.json").read_text())
        self.assertGreater(len(manifest["files"]),0)

    def test_cutoff_mismatch_refused(self):
        with self.assertRaisesRegex(ValueError,"cutoff"):
            plot_results.run(cfg=self.cfg,stats_dir=self.stats,out_dir=self.figures,cut_year=2022)

    def test_missing_stats_refused(self):
        with self.assertRaises(FileNotFoundError):
            plot_results.generate_set(self.root/"not_found",self.root/"absent",self.cfg,self.log)

    def test_manifest_captions_and_no_duplicates(self):
        files=self.manifest["files"]
        self.assertEqual(len(files),len({x["file"] for x in files}))
        self.assertTrue(all(x["caption"] for x in files))
        beyond=next(x["caption"] for x in files if x["file"]=="fig_beyond_trend.png")
        self.assertIn("denominator",beyond)

    def test_optional_empty_data_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            writer=plot_results.Writer(d,65,self.log)
            plot_results.discovered(writer,pd.DataFrame(),2023,5)
            plot_results.breakpoint_scan(writer,pd.DataFrame(),2023,True)
            manifest=writer.finish()
            self.assertEqual(len(manifest["files"]),0)
            self.assertEqual(len(manifest["skipped"]),2)

    def test_stale_owned_figure_removed_but_unrelated_file_kept(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            old=root/"fig_old.png";old.write_bytes(b"old")
            keep=root/"personal.png";keep.write_bytes(b"keep")
            (root/"figure_manifest.json").write_text(json.dumps({"files":[{"file":"fig_old.png"}]}))
            plot_results.Writer(root,65,self.log).finish()
            self.assertFalse(old.exists())
            self.assertTrue(keep.exists())

    def test_output_dir_priority(self):
        self.assertEqual(plot_results.resolve_figures_dir(self.cfg,"custom"),Path("custom"))
        self.assertEqual(plot_results.resolve_figures_dir(self.cfg),Path("outputs/figures"))


if __name__=="__main__":
    unittest.main()
