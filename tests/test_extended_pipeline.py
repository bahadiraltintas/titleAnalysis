import tempfile
import unittest
from pathlib import Path
import pandas as pd
import yaml
from annotation_fixtures import synthetic_annotations
from tools import evaluate_validation, analyze_core_sensitivity, analyze_inference

class ExtensionTests(unittest.TestCase):
    def test_core_selection(self):
        corpus=pd.DataFrame({"year":[2021,2021,2022,2022],"is_xpac":[False,True,False,None]})
        core,audit=analyze_core_sensitivity.select_core(corpus)
        self.assertEqual(len(core),2)
        self.assertEqual(audit.expansion_n.sum(),1)
        self.assertEqual(audit.unknown_n.sum(),1)

    def test_collision(self):
        self.assertAlmostEqual(float(analyze_inference.collision([2,1])),1/3)

    def test_no_previous_annotations_used(self):
        cfg=yaml.safe_load(Path("config.yaml").read_text())
        labels,audit=synthetic_annotations(cfg)
        blind=labels.copy()
        for col in blind.columns[2:]: blind[col]=""
        with tempfile.TemporaryDirectory() as out:
            state=evaluate_validation.run(blind,audit,cfg,out)
            self.assertEqual(state["status"],"awaiting_annotations")
            self.assertFalse((Path(out)/"agreement.csv").exists())
            self.assertTrue((Path(out)/"deterministic_checks.csv").exists())
