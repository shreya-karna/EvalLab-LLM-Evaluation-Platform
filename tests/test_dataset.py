import pytest
from evallab.dataset import load_jsonl,save_jsonl
from evallab.models import EvaluationCase

def test_jsonl_round_trip(tmp_path):
    path=tmp_path/"cases.jsonl"
    cases=[EvaluationCase("one","Question?","Answer","Context",{"tag":"demo"})]
    save_jsonl(cases,path)
    assert load_jsonl(path)==cases

def test_load_skips_blank_and_comment_lines(tmp_path):
    path=tmp_path/"cases.jsonl"
    path.write_text('\n# comment\n{"id":"x","prompt":"Hi"}\n',encoding="utf-8")
    assert len(load_jsonl(path))==1

def test_invalid_row_reports_line_number(tmp_path):
    path=tmp_path/"bad.jsonl"
    path.write_text('{"id":"ok","prompt":"Hi"}\nnot-json\n',encoding="utf-8")
    with pytest.raises(ValueError,match="line 2"):
        load_jsonl(path)

def test_case_requires_id_and_prompt():
    with pytest.raises(ValueError):
        EvaluationCase("","prompt")
    with pytest.raises(ValueError):
        EvaluationCase("id"," ")
