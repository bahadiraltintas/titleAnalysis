import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import yaml
from annotation_fixtures import synthetic_annotations

from tools import build_validation_sample, evaluate_validation, llm_handoff, openai_annotation

class FakeResponse:
    def __init__(self, annotations, i, status="completed", model="gpt-6.2-sol"):
        self.status=status
        self.output_text=json.dumps({"annotations":annotations})
        self._raw={"id":f"fixture-{i}","status":status,"model":model,
                   "usage":{"input_tokens":100,"output_tokens":50}}
    def model_dump(self,mode="json"):
        return dict(self._raw)

class FakeClient:
    def __init__(self,labels,fail_at=None,malformed=False):
        self.labels=labels.set_index("validation_id",drop=False)
        self.calls=[]
        self.fail_at=fail_at
        self.malformed=malformed
        self.responses=SimpleNamespace(create=self.create)
    def create(self,**kwargs):
        self.calls.append(kwargs)
        i=len(self.calls)
        if i==self.fail_at:
            raise RuntimeError("fixture interruption")
        payload=json.loads(kwargs["input"][1]["content"])
        assert set(payload)=={"records"}
        assert all(set(r)=={"validation_id","title"} for r in payload["records"])
        assert kwargs["store"] is False
        assert kwargs["text"]["format"]["strict"] is True
        assert "tools" not in kwargs
        annotations=[]
        for r in payload["records"]:
            row=self.labels.loc[r["validation_id"]].to_dict()
            row.pop("title")
            annotations.append(row)
        if self.malformed: annotations[0]["validation_id"]="wrong"
        return FakeResponse(annotations,i)

class OpenAIAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.cfg=yaml.safe_load(Path("config.yaml").read_text())
        self.labels,self.audit=synthetic_annotations(self.cfg)
        self.blind=self.labels.copy()
        self.blind[build_validation_sample.MANUAL_COLUMNS]=""
        source=self.root/"sample.csv";self.blind.to_csv(source,index=False)
        llm_handoff.export_request(self.blind,source,self.cfg,self.root)
        self.cfg["validation"]["openai"].update(enabled=True,batch_size=2)
    def test_disabled_never_calls(self):
        self.cfg["validation"]["openai"]["enabled"]=False
        with patch.object(openai_annotation,"make_client",side_effect=AssertionError("no paid API")):
            self.assertEqual(openai_annotation.run(self.blind,self.cfg,self.root),[])
    def test_api_roundtrip_and_reuse(self):
        client=FakeClient(self.labels)
        files=openai_annotation.run(self.blind,self.cfg,self.root,client=client)
        self.assertEqual(len(client.calls),3)
        self.assertTrue(all(p.is_file() for p in files))
        _,meta,state=llm_handoff.load_response(self.blind,self.cfg,self.root)
        self.assertEqual(state["status"],"completed",state)
        self.assertEqual(meta["usage"]["output_tokens"],150)
        self.assertEqual(meta["model_id"],"gpt-6.2-sol")
        state=evaluate_validation.run(self.blind,self.audit,self.cfg,self.root/"evaluation",handoff_root=self.root)
        self.assertEqual(state["status"],"completed")
        with patch.object(openai_annotation,"make_client",side_effect=AssertionError("no repeated API")):
            openai_annotation.run(self.blind,self.cfg,self.root)
    def test_resume_after_error(self):
        client=FakeClient(self.labels,fail_at=2)
        with self.assertRaisesRegex(RuntimeError,"fixture|RuntimeError"):
            openai_annotation.run(self.blind,self.cfg,self.root,client=client)
        self.assertEqual(len(list((self.root/"llm_api_cache").rglob("batch_*.json"))),1)
        self.assertFalse((self.root/llm_handoff.RESPONSE/llm_handoff.ANNOTATIONS).exists())
        second=FakeClient(self.labels)
        openai_annotation.run(self.blind,self.cfg,self.root,client=second)
        self.assertEqual(len(second.calls),2)
    def test_request_limit_blocks_before_calls(self):
        self.cfg["validation"]["openai"]["max_requests"]=1
        client=FakeClient(self.labels)
        with self.assertRaisesRegex(ValueError,"exceeding"):
            openai_annotation.run(self.blind,self.cfg,self.root,client=client)
        self.assertEqual(client.calls,[])
    def test_invalid_model_output_not_published(self):
        client=FakeClient(self.labels,malformed=True)
        with self.assertRaisesRegex(ValueError,"validation"):
            openai_annotation.run(self.blind,self.cfg,self.root,client=client)
        self.assertFalse((self.root/llm_handoff.RESPONSE/llm_handoff.ANNOTATIONS).exists())
        self.assertEqual(len(list((self.root/"llm_api_cache").rglob("failed_batch_*.json"))),1)
