import pytest
from evallab.judges import CallableJudge,parse_judge_score

def test_parse_score():
    assert parse_judge_score('{"score":0.75}')==0.75

@pytest.mark.parametrize("payload",['{}','not json','{"score":2}','{"score":-1}'])
def test_invalid_judge_payload(payload):
    with pytest.raises(ValueError):
        parse_judge_score(payload)

def test_callable_judge_range():
    assert CallableJudge(lambda **_:0.8).score(prompt="q",response="a")==0.8
    with pytest.raises(ValueError):
        CallableJudge(lambda **_:3).score(prompt="q",response="a")
