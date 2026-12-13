import numpy as np
import pandas as pd
import pytest

from src.submission.make import SubmissionError, validate_submission

SAMPLE = pd.DataFrame({"ID": ["a", "b", "c"], "Target": [0.5, 0.5, 0.5]})


def good():
    return pd.DataFrame({"ID": ["a", "b", "c"], "Target": [0.1, 0.9, 0.3]})


def test_valid_passes():
    assert validate_submission(good(), SAMPLE, "ID", "proba")


@pytest.mark.parametrize("mutate", [
    lambda d: d[["Target", "ID"]],                                   # column order
    lambda d: d.rename(columns={"Target": "target"}),                # column name
    lambda d: d.iloc[:2],                                            # row count
    lambda d: d.assign(ID=["a", "a", "c"]),                          # duplicate id
    lambda d: d.assign(ID=["a", "b", "x"]),                          # wrong id
    lambda d: d.iloc[[1, 0, 2]].reset_index(drop=True),              # order
    lambda d: d.assign(Target=[0.1, np.nan, 0.3]),                   # missing
    lambda d: d.assign(Target=[0.1, np.inf, 0.3]),                   # inf
    lambda d: d.assign(Target=[0.1, 1.2, 0.3]),                      # proba range
    lambda d: d.assign(Target=["x", "y", "z"]),                      # dtype
])
def test_failures_caught(mutate):
    with pytest.raises(SubmissionError):
        validate_submission(mutate(good()), SAMPLE, "ID", "proba")


def test_unseen_label_caught():
    sub = pd.DataFrame({"ID": ["a", "b", "c"], "Target": ["cat", "dog", "emu"]})
    with pytest.raises(SubmissionError):
        validate_submission(sub, SAMPLE, "ID", "label", allowed_labels=["cat", "dog"])
