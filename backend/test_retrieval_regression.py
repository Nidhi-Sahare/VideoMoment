import importlib.util
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

class RetrievalRegressionTests(unittest.TestCase):
    def test_degenerate_interval_is_skipped_and_ranks_remain_sequential(self):
        mocks={
            "multimodal_retrieval":types.SimpleNamespace(get_multimodal_results=lambda **kwargs:[{}]),
            "temporal_localization":types.SimpleNamespace(localize_moments=lambda *args:[]),
            "query_analysis":types.SimpleNamespace(analyze_query=lambda query:{},tokenize=lambda value:value.split())
        }
        with patch.dict(sys.modules,mocks):
            spec=importlib.util.spec_from_file_location("retrieval_service_regression",pathlib.Path(__file__).with_name("retrieval_service.py"))
            service=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(service)
        service.get_multimodal_results=lambda **kwargs:[{}]
        service.localize_moments=lambda *args:[
            {"video_duration":8,"peak_timestamp":8,"relevance_score":1},
            {"video_duration":8,"improved_interval":(4,8),"peak_timestamp":6,"relevance_score":0.9},
            {"video_duration":8,"improved_interval":(0,1),"peak_timestamp":0.5,"relevance_score":0.8}
        ]
        with tempfile.NamedTemporaryFile() as video:
            result=service.search_video(video.name,"screen",top_k=2)
        self.assertEqual(result["total_results"],2)
        self.assertEqual([m["rank"] for m in result["moments"]],[1,2])
        self.assertTrue(all(m["end"]>m["start"] for m in result["moments"]))

if __name__=="__main__":
    unittest.main()
