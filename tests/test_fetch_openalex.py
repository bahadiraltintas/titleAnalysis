import copy
import io
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import yaml

from tools import fetch_openalex as f


def item(i, year, title=None, field=True):
    primary = {"id": "https://openalex.org/T10001", "display_name": "Engineering Education",
               "score": 0.8,
               "domain": {"id": "https://openalex.org/domains/3", "display_name": "Physical Sciences"},
               "field": {"id": "https://openalex.org/fields/15", "display_name": "Chemical Engineering"},
               "subfield": {"id": "https://openalex.org/subfields/1501", "display_name": "General Chemical Engineering"}}
    return {"id": f"https://openalex.org/W{i}", "title": title if title is not None else f"Title {i}",
            "display_name": None, "publication_year": year, "publication_date": f"{year}-01-01",
            "language": "en", "type": "article", "doi": "",
            "is_xpac": False,
            "primary_topic": primary if field else None,
            "topics": [primary, {"id": "https://openalex.org/T10002", "display_name": "Education",
                                 "score": 0.1, "subfield": {"id": "https://openalex.org/subfields/3304",
                                                           "display_name": "Education"}}] if field else []}


class FetchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = yaml.safe_load(Path("config.yaml").read_text())
        self.cfg["study"].update(data_path=str(self.root/"sample.csv.gz"),
                                 field_lookup_path=str(self.root/"fields.csv.gz"), years=[2023, 2024])
        self.cfg["openalex"].update(target_per_year={"all_en": 3}, per_page=2, sleep_sec=0)
        self.log = logging.getLogger("fetch-test")

    def fake_page(self, spec, page, cfg, logger):
        year = int(spec["filter"].split(":")[-1])
        base = year * 10
        data = [item(base, year, "Beyond Learning: Evidence"),
                item(base+1, year, "NA", field=False), item(base+2, year, "A plain title")]
        return {"results": data[(page-1)*2:page*2], "meta": {"count": 100000}}

    def test_config_and_request_no_topic_filter(self):
        spec = f.request_spec(self.cfg, 2023, 3)
        self.assertEqual(spec["filter"], "type:article,language:en,publication_year:2023")
        self.assertEqual(spec["sample"], 3)
        self.assertEqual(spec["seed"], 42)
        self.assertEqual(spec["corpus"], "all")
        self.assertNotIn("search", spec)
        self.assertNotIn("sort", spec)

    def test_large_sample_page_cap(self):
        self.cfg["openalex"]["per_page"] = 99
        spec = f.request_spec(self.cfg, 2023, 10000)
        self.assertLessEqual(__import__("math").ceil(10000/spec["per_page"])*spec["per_page"],10000)

    def test_fetch_save_reuse_and_fields(self):
        with patch.object(f, "request_page", side_effect=self.fake_page) as api:
            df = f.run(self.cfg, "fetch", logger=self.log)
            self.assertEqual(api.call_count, 4)
        self.assertEqual(len(df), 6)
        self.assertFalse(df.id.duplicated().any())
        self.assertIn("A plain title", df.title.tolist())
        self.assertIn("Beyond Learning: Evidence", df.title.tolist())
        self.assertEqual(len(df[df.field_name==""]), 2)
        with patch.object(f, "request_page", side_effect=AssertionError("must not fetch")):
            reused = f.run(self.cfg, "reuse", logger=self.log)
            self.assertIn("NA", reused.title.tolist())
            self.assertEqual(len(reused), len(df))
        manifest = f.read_json(f.manifest_path(self.cfg["study"]["data_path"]))
        self.assertEqual(manifest["retained_total"],6)
        self.assertEqual(manifest["annual_audit"][0]["missing_field"],1)
        self.assertEqual(manifest["annual_audit"][0]["missing_domain"],1)
        self.assertEqual(manifest["annual_audit"][0]["missing_subfield"],1)
        self.assertEqual(manifest["annual_audit"][0]["missing_topic"],1)
        lookup = pd.read_csv(self.cfg["study"]["field_lookup_path"], keep_default_na=False)
        self.assertEqual(len(lookup),6)
        self.assertTrue(set(f.CLASSIFICATION_COLUMNS).issubset(lookup.columns))
        self.assertEqual(lookup.loc[0,"domain_name"],"Physical Sciences")
        self.assertEqual(lookup.loc[0,"subfield_name"],"General Chemical Engineering")
        self.assertEqual(json.loads(lookup.loc[0,"topics_json"])[1]["subfield"]["display_name"],"Education")

    def test_resume_page_after_interruption(self):
        def interrupted(spec, page, cfg, logger):
            if page == 2:
                raise RuntimeError("simulated interruption")
            return self.fake_page(spec, page, cfg, logger)
        with patch.object(f, "request_page", side_effect=interrupted):
            with self.assertRaises(RuntimeError):
                f.run(self.cfg, "fetch", logger=self.log)
        with patch.object(f, "request_page", side_effect=self.fake_page) as api:
            self.assertEqual(len(f.run(self.cfg, "fetch", logger=self.log)), 6)
            self.assertEqual(api.call_count, 3)

    def test_exclusions_and_same_title_different_ids(self):
        year=2023
        pages=[{"payload":{"results":[item(1,year,"Same Title"),item(2,year,"Same Title"),
                    item(2,year,"Same Title"),item(3,year," ")]}}]
        rows, audit=f.records_from_pages(pages,self.cfg,year,4,self.log)
        self.assertEqual(len(rows),2)
        self.assertEqual(audit["duplicate_id"],1)
        self.assertEqual(audit["empty_title"],1)

    def test_primary_and_secondary_topics_not_mixed(self):
        rec = item(1, 2023)
        classification = f.extract_classification(rec)
        self.assertEqual(classification["field_name"], "Chemical Engineering")
        self.assertEqual(classification["topic_name"], "Engineering Education")
        self.assertEqual(classification["topic_score"], 0.8)
        self.assertEqual(len(json.loads(classification["topics_json"])), 2)
        self.assertNotIn("Education", classification["field_name"])

    def test_missing_primary_metadata_preserved(self):
        rec = item(1, 2023, field=False)
        rec["topics"] = [{"id": "https://openalex.org/T10002", "display_name": "Education"}]
        result = f.extract_classification(rec)
        self.assertEqual(result["field_name"], "")
        self.assertEqual(result["domain_id"], "")
        self.assertEqual(result["topic_name"], "")
        self.assertIsNone(result["topic_score"])
        self.assertEqual(len(json.loads(result["topics_json"])), 1)

    def test_wrong_year_rejected(self):
        with self.assertRaisesRegex(ValueError,"outside"):
            f.records_from_pages([{"payload":{"results":[item(1,2024)]}}],self.cfg,2023,1,self.log)

    def test_request_parameters_and_secret_not_persisted(self):
        payload={"results":[item(1,2023)],"meta":{"count":500,"request_url":"secret-key"}}
        def fake_urlopen(req, timeout):
            parsed=parse_qs(urlsplit(req.full_url).query)
            self.assertEqual(parsed["sample"],["3"])
            self.assertEqual(parsed["seed"],["42"])
            self.assertEqual(parsed["page"],["1"])
            self.assertEqual(parsed["api_key"],["secret-key"])
            self.assertNotIn("cursor", parsed)
            return io.BytesIO(json.dumps(payload).encode())
        with patch.dict(os.environ,{"OPENALEX_API_KEY":"secret-key"}), patch.object(f,"urlopen",side_effect=fake_urlopen):
            result=f.request_page(f.request_spec(self.cfg,2023,3),1,self.cfg,self.log)
        self.assertNotIn("secret-key",json.dumps(result))

    def test_corrupt_checkpoint_detected(self):
        spec=f.request_spec(self.cfg,2023,3)
        path=f.checkpoint_dir(self.cfg,2023,spec)/"page_001.json"
        with patch.object(f,"request_page",side_effect=self.fake_page):
            f.load_or_fetch_page(spec,1,path,self.cfg,self.log)
        entry=f.read_json(path)
        entry["payload"]["results"][0]["title"]="modified"
        f.write_json(path,entry)
        with self.assertRaisesRegex(ValueError,"integrity"):
            f.load_or_fetch_page(spec,1,path,self.cfg,self.log)

    def test_changed_sampling_seed_blocks_reuse(self):
        with patch.object(f,"request_page",side_effect=self.fake_page):
            f.run(self.cfg,"fetch",logger=self.log)
        self.cfg["openalex"]["sampling_seed"]=43
        with self.assertRaisesRegex(ValueError,"does not match"):
            f.run(self.cfg,"reuse",logger=self.log)

    def test_wrong_corpus_data_checksum_blocks_reuse(self):
        with patch.object(f,"request_page",side_effect=self.fake_page):
            f.run(self.cfg,"fetch",logger=self.log)
        with Path(self.cfg["study"]["data_path"]).open("ab") as out:
            out.write(b"corruption")
        with self.assertRaisesRegex(ValueError,"checksum"):
            f.run(self.cfg,"reuse",logger=self.log)

    def test_force_overwrite_refetches_all_pages(self):
        with patch.object(f, "request_page", side_effect=self.fake_page):
            f.run(self.cfg, "fetch", logger=self.log)
        with patch.object(f, "request_page", side_effect=self.fake_page) as api:
            f.run(self.cfg, "fetch", force_overwrite=True, logger=self.log)
            self.assertEqual(api.call_count, 4)

    def test_missing_key_stops_before_request(self):
        self.cfg["openalex"]["api_key"] = ""
        with patch.dict(os.environ, {"OPENALEX_API_KEY": ""}), patch.object(f, "urlopen") as api:
            with self.assertRaisesRegex(RuntimeError,"OPENALEX_API_KEY"):
                f.request_page(f.request_spec(self.cfg,2023,3),1,self.cfg,self.log)
            api.assert_not_called()

    def test_publication_type_and_filters_guarded(self):
        self.cfg["openalex"]["queries"]["all_en"]["title_search"]="AI"
        with self.assertRaises(ValueError):
            f.validate_config(self.cfg)


if __name__ == "__main__":
    unittest.main()
