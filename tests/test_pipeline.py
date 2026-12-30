import copy
import io
import json
import logging
import tempfile
import unittest
from contextlib import redirect_stdout,redirect_stderr
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

import pipeline
from tools import fetch_openalex as fetch
from tools import build_validation_sample as validation


def mocked_page(spec,page,cfg,logger):
    year=int(spec["filter"].split(":")[-1])
    target=spec["sample"]
    rows=[]
    for i in range(target):
        label="Education" if i%2 else "Engineering"
        title=("Beyond traditional learning methods: Evidence from schools" if i <= year-2018
               else "Navigating academic methods today: Evidence from classrooms" if i%2
               else "An article without a colon")
        primary={"id":f"https://openalex.org/T{100+(i%2)}","display_name":label+" topic","score":.9,
                 "domain":{"id":f"D{i%2}","display_name":label+" domain"},
                 "field":{"id":f"F{i%2}","display_name":label},
                 "subfield":{"id":f"S{i%2}","display_name":label+" subfield"}}
        rows.append({"id":f"https://openalex.org/W{year}{i:03d}","title":title,"display_name":title,
                     "publication_year":year,"publication_date":f"{year}-01-01","language":"en",
                     "type":"article","doi":"","primary_topic":primary,"topics":[primary],"is_xpac":False})
    n=spec["per_page"]
    return {"results":rows[(page-1)*n:page*n],"meta":{"count":50000}}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.cfg=yaml.safe_load(Path("config.yaml").read_text())
        self.cfg["study"].update(data_path=str(self.root/"corpus.csv.gz"),
                output_dir=str(self.root/"outputs"),figures_dir=str(self.root/"figures"),
                field_lookup_path=str(self.root/"fields.csv.gz"))
        self.cfg["openalex"].update(target_per_year={"all_en":6},per_page=3,sleep_sec=0)
        self.cfg["analysis"]["rarefaction"]["replicates"]=3
        self.cfg["analysis"]["min_field_year_n"]=2
        self.cfg["analysis"]["min_ngram_total_count"]=2
        self.cfg["breakpoints"]["min_field_total_n"]=6
        self.cfg["plotting"]["dpi"]=60
        self.cfg["plotting"]["top_openings_limit"]=4
        self.cfg["validation"]["per_stratum"]=2
        self.cfg["inference"]["replicates"]=200
        self.log=logging.getLogger("pipeline-tests")

    def test_full_end_to_end_with_mocked_api(self):
        with patch.object(fetch,"request_page",side_effect=mocked_page) as api:
            report=pipeline.execute(self.cfg,mode="fetch",logger=self.log)
        self.assertEqual(api.call_count,18)
        self.assertEqual(report["status"],"completed")
        self.assertEqual(report["retained_titles"],54)
        self.assertEqual(report["feature_columns"],111)
        self.assertTrue(all(x["status"]=="completed" for x in report["stages"].values()))
        self.assertGreater(report["validation_sample_n"],0)
        out=Path(self.cfg["study"]["output_dir"])
        self.assertTrue((out/"titles_featured.csv.gz").is_file())
        self.assertTrue((out/"sensitivity/exclude_2026/yearly_metrics.csv").is_file())
        self.assertTrue((out/"sensitivity/core_only/sensitivity/exclude_2026/yearly_metrics.csv").is_file())
        self.assertTrue((out/"inference/period_contrasts.csv").is_file())
        self.assertTrue((out/"inference/known_domain_collision.csv").is_file())
        self.assertTrue((out/"llm_context/annual_title_context.csv").is_file())
        self.assertEqual(report["validation_evaluation"]["status"],"awaiting_annotations")
        self.assertTrue((Path(self.cfg["study"]["figures_dir"])/"manuscript/opening_collision.png").is_file())
        self.assertTrue((Path(self.cfg["study"]["figures_dir"])/"fig_beyond_trend.pdf").is_file())
        blind=pd.read_csv(out/"validation_sample.csv",keep_default_na=False)
        self.assertEqual(blind.columns.tolist(),validation.BLIND_COLUMNS)
        self.assertTrue((blind[validation.MANUAL_COLUMNS]=="").all().all())
        for artifact in report["artifacts"]:
            self.assertEqual(artifact["sha256"],fetch.file_hash(artifact["path"]))
        on_disk=json.loads((out/"pipeline_manifest.json").read_text())
        self.assertEqual(on_disk["status"],"completed")
        with patch.object(fetch,"request_page",side_effect=AssertionError("no API reuse")):
            reused=pipeline.execute(self.cfg,mode="reuse",fetch_only=True,logger=self.log)
        self.assertEqual(reused["retained_titles"],54)
        self.assertEqual(reused["stages"]["statistics"]["status"],"skipped")
        self.assertEqual(reused["run_type"],"fetch_only")

    def test_dry_run_has_no_io_or_api(self):
        path=self.root/"config.yaml";path.write_text(yaml.safe_dump(self.cfg))
        stdout=io.StringIO()
        with patch.object(fetch,"request_page",side_effect=AssertionError("no API")),redirect_stdout(stdout):
            self.assertEqual(pipeline.main(["--config",str(path),"--dry-run"]),0)
        result=json.loads(stdout.getvalue())
        self.assertEqual(result["target_total"],54)
        self.assertFalse(Path(self.cfg["study"]["output_dir"]).exists())

    def test_relative_paths_and_cli_output_override(self):
        path=self.root/"config.yaml"
        cfg=copy.deepcopy(self.cfg);cfg["study"].update(data_path="data/sample.csv.gz",output_dir="outputs",
            figures_dir="outputs/figures",field_lookup_path="data/fields.csv.gz")
        path.write_text(yaml.safe_dump(cfg))
        args=pipeline.build_parser().parse_args(["--output-dir",str(self.root/"elsewhere")])
        result=pipeline.load_config(path,args)
        self.assertEqual(result["study"]["data_path"],str(self.root/"data/sample.csv.gz"))
        self.assertEqual(result["study"]["figures_dir"],str(self.root/"elsewhere/figures"))

    def test_annotations_protected_before_api_calls(self):
        out=Path(self.cfg["study"]["output_dir"]);out.mkdir()
        df=pd.DataFrame([{k:("1" if k=="manual_has_ascii_colon" else "sample" if k=="title" else "V000001" if k=="validation_id" else "") for k in validation.BLIND_COLUMNS}])
        df.to_csv(out/"validation_sample.csv",index=False)
        with patch.object(fetch,"run",side_effect=AssertionError("must stop before fetch")):
            with self.assertRaisesRegex(ValueError,"Annotated validation file"):
                pipeline.execute(self.cfg,logger=self.log)
        self.assertEqual(pd.read_csv(out/"validation_sample.csv")["manual_has_ascii_colon"].iloc[0],1)

    def test_unknown_validation_destination_protected(self):
        out=Path(self.cfg["study"]["output_dir"]);out.mkdir()
        (out/"validation_sample.csv").write_text("unknown\ncontent\n")
        with self.assertRaisesRegex(ValueError,"not a recognized"):
            pipeline.execute(self.cfg,logger=self.log)

    def test_failure_manifest_records_stage_and_masks_secret(self):
        self.cfg["openalex"]["api_key"]="secret-fixture"
        with patch.object(fetch,"request_page",side_effect=RuntimeError("failure secret-fixture")):
            with self.assertRaises(RuntimeError):
                pipeline.execute(self.cfg,mode="fetch",logger=self.log)
        out=Path(self.cfg["study"]["output_dir"])
        text=(out/"pipeline_manifest.json").read_text()
        self.assertNotIn("secret-fixture",text)
        self.assertNotIn("secret-fixture",(out/"run_config.yaml").read_text())
        report=json.loads(text)
        self.assertEqual(report["status"],"failed")
        self.assertEqual(report["stages"]["fetch"]["status"],"failed")
        self.assertEqual(report["stages"]["statistics"]["status"],"pending")

    def test_path_collision_guard(self):
        with self.assertRaisesRegex(ValueError,"collide"):
            pipeline.execute(self.cfg,validation_out=self.cfg["study"]["data_path"].replace(".gz",""),log_file=self.cfg["study"]["data_path"],logger=self.log)

    def test_reuse_force_overwrite_invalid(self):
        with self.assertRaises(ValueError):
            pipeline.execute(self.cfg,mode="reuse",force_overwrite=True,logger=self.log)

    def test_cli_real_config_dry_run_target(self):
        stdout=io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(pipeline.main(["--config","config.yaml","--dry-run"]),0)
        self.assertEqual(json.loads(stdout.getvalue())["target_total"],90000)


if __name__=="__main__":
    unittest.main()
