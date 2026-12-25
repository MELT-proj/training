"""infra/restore_el_sigma.py: the Greek final sigma put back into text that lost it."""

import importlib.util
from pathlib import Path

import pytest


_spec = importlib.util.spec_from_file_location(
    "restore_el_sigma", Path(__file__).resolve().parents[1] / "infra" / "restore_el_sigma.py"
)
res = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(res)

# FLEURS-style sentences: full, punctuated, cased
CLEAN = [
    "Οι μεγαλύτερες ηλεκτρονικές πλατφόρμες της Ευρώπης άλλαξαν τους κανόνες τους.",
    "Ο πρόεδρος της Επιτροπής μίλησε για τις πλατφόρμες.",
] * 6
VOCAB = res.word_counts(CLEAN)


def test_restores_words_that_only_exist_with_the_sigma():
    damaged = "Οι μεγαλύτερε ηλεκτρονικέ πλατφόρμε, ο πρόεδρο."
    text, n = res.restore_final_sigma(damaged, VOCAB)
    assert text == "Οι μεγαλύτερες ηλεκτρονικές πλατφόρμες, ο πρόεδρος."
    assert n == 4


def test_leaves_clean_text_other_scripts_and_ambiguous_words_alone():
    for line in CLEAN:
        assert res.restore_final_sigma(line, VOCAB) == (line, 0)
    assert res.restore_final_sigma("the European Union 2026", VOCAB) == ("the European Union 2026", 0)
    # both forms are common words: a word list cannot decide, so nothing is added
    vocab = res.word_counts(["τη ημέρα", "της ημέρας"] * 10)
    assert res.restore_final_sigma("τη Ευρώπη", vocab) == ("τη Ευρώπη", 0)


def test_all_capitals_get_a_capital_sigma():
    assert res.restore_final_sigma("ΠΡΌΕΔΡΟ", VOCAB) == ("ΠΡΌΕΔΡΟΣ", 1)


def test_script_writes_a_copy_and_leaves_the_input(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    clean, source, out = tmp_path / "clean.parquet", tmp_path / "in.parquet", tmp_path / "out.parquet"
    pq.write_table(pa.table({"text": CLEAN}), clean)
    pq.write_table(pa.table({"cut_id": ["a", "b"], "text": ["ο πρόεδρο", None]}), source)
    monkeypatch.setattr(
        "sys.argv", ["x", "--clean", str(clean), "--input", str(source), "--out", str(out)]
    )
    res.main()
    assert pq.read_table(out).to_pydict() == {"cut_id": ["a", "b"], "text": ["ο πρόεδρος", ""], "n_restored": [1, 0]}
    assert pq.read_table(source).column("text").to_pylist() == ["ο πρόεδρο", None]
