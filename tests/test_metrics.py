import pytest
from evallab.metrics import aggregate,exact_match,faithfulness_overlap,keyword_coverage,token_f1

def test_exact_match_normalizes_case_and_punctuation():
    assert exact_match("Paris!"," paris ")==1.0
    assert exact_match("London","Paris")==0.0

def test_token_f1_order_repetition_and_empty():
    assert token_f1("red blue","blue red")==1.0
    assert token_f1("red red","red")==pytest.approx(2/3)
    assert token_f1("","")==1.0
    assert token_f1("word","")==0.0

def test_keyword_coverage():
    assert keyword_coverage("blue blue sky","blue sky sky")==1.0
    assert keyword_coverage("blue","blue sky")==0.5
    assert keyword_coverage("anything","")==1.0

def test_faithfulness_overlap_is_lexical_heuristic():
    assert faithfulness_overlap("Paris is France","Paris is the capital of France")==1.0
    assert faithfulness_overlap("unrelated words","Paris France")==0.0
    assert faithfulness_overlap("answer","")==0.0

def test_aggregate_only_averages_present_values():
    assert aggregate([{"a":1.0},{"a":0.0,"b":0.5}])=={"a":0.5,"b":0.5}
    assert aggregate([])=={}
