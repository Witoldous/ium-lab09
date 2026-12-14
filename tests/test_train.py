"""Lab 9: testy parametru C z train.py."""

import pytest

from train import build_pipeline, parse_args


def test_c_from_cli():
    assert parse_args(["--C", "0.1"]).C == 0.1


@pytest.mark.parametrize("bad", ["0", "-1", "abc"])
def test_c_must_be_positive_number(bad):
    with pytest.raises(SystemExit):
        parse_args(["--C", bad])


def test_c_reaches_model():
    assert build_pipeline(0.5).named_steps["clf"].C == 0.5
