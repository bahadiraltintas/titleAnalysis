import tempfile
import unittest
import json
from pathlib import Path
import pandas as pd
import yaml
from annotation_fixtures import synthetic_annotations
from tools import llm_handoff, evaluate_validation, build_validation_sample, fetch_openalex

class HandoffTests(unittest.TestCase):
    def test_request_response_roundtrip(self):
        cfg=yaml.safe_load(Path("config.yaml").read_text())
        original,audit=synthetic_annotations(cfg)
        blind=original.copy()
        blind[build_validation_sample.MANUAL_COLUMNS]=""
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/"sample.csv";blind.to_csv(source,index=False)
            sample,prompt=llm_handoff.export_request(blind,source,cfg,root)
            self.assertEqual(set(p.name for p in sample.parent.iterdir()),{"annotation_prompt.md","validation_sample.csv"})
            self.assertNotIn("sampling_weight",sample.read_text())
            self.assertIn("from_to_colon",prompt.read_text())
            self.assertIsNone(llm_handoff.load_response(blind,cfg,root)[2])
            response=root/llm_handoff.RESPONSE;response.mkdir()
            labels=response/llm_handoff.ANNOTATIONS;original.to_csv(labels,index=False)
            metadata=response/llm_handoff.MANIFEST
            manifest={"status":"completed","input_file":sample.name,"output_file":labels.name,
                      "row_count":len(blind),"provider":None,"model_id":None,"annotated_at_utc":None,
                      "temperature":None,"top_p":None,"input_sha256":fetch_openalex.file_hash(sample),
                      "prompt_sha256":fetch_openalex.file_hash(prompt),"notes":"test fixture only"}
            metadata.write_text(json.dumps(manifest))
            state=evaluate_validation.run(blind,audit,cfg,root/"eval",handoff_root=root)
            self.assertEqual(state["status"],"completed",state)
            self.assertEqual(state["hash_status"]["input_sha256"],"verified")
            agreement=pd.read_csv(root/"eval"/"agreement.csv")
            r=agreement[(agreement.endpoint=="initial_ing")&(agreement.weighting=="weighted")].iloc[0]
            self.assertAlmostEqual(r.accuracy,1.0,places=5)
            # Corrupted response must not be treated as valid.
            bad=original.copy();bad.loc[0,"title"]="changed";bad.to_csv(labels,index=False)
            state=evaluate_validation.run(blind,audit,cfg,root/"eval",handoff_root=root)
            self.assertEqual(state["status"],"invalid_annotations")
            self.assertFalse((root/"eval"/"agreement.csv").exists())
            original.to_csv(labels,index=False)
            manifest["prompt_sha256"]="0"*64;metadata.write_text(json.dumps(manifest))
            self.assertEqual(llm_handoff.load_response(blind,cfg,root)[2]["status"],"invalid_annotations")
            manifest["prompt_sha256"]=None;metadata.write_text(json.dumps(manifest))
            self.assertEqual(llm_handoff.load_response(blind,cfg,root)[2]["hash_status"]["prompt_sha256"],"not_reported")
