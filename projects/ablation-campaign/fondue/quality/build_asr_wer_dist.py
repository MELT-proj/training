#!/usr/bin/env python3
"""Rebuild ``asr_wer_dist.json``, the WER histograms build_fondue_mix.py takes surviving hours from.

Reads the ASR-WER sidecars (``<asr_root>/<leaf>/asr_wer.parquet``) and the durations of the
same rows (``<stats_root>/<leaf>/cuts.parquet``). It reads the sidecars' float32 scores, not
the u16 score arrays: the quantised values move cuts across bin edges and do not reproduce
the histograms. A group is (corpus, language, recognizer) over every split of the corpus;
Granary's ``ast`` leaves are their own corpus.

``--fold`` applies ``infra/wer_norm.py`` (the fold ``infra/build_asr_scores.py`` writes into
the score arrays). Only scored rows count. ``--like`` limits the output to the groups of an
existing file and keeps its order, so that a rebuild can be compared with it. With both, the
groups of languages the fold does not touch are copied from that file, so that only the fold moves.

    python build_asr_wer_dist.py --asr_root .../shar-asr-wer --stats_root .../shar-stats \\
        --like asr_wer_dist.json --out asr_wer_dist.fold.json [--fold]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq


sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "infra"))

import wer_norm  # noqa: E402


STEP, BINS = 0.05, 30  # the histograms carry BINS + 1 entries, the last one the overflow
GROUP_Q = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
CORPUS_Q = (0.5, 0.9, 0.95, 0.99)
TRAIN_ONLY = ("falar",)  # added to the file later, from its train split alone
EU = frozenset("bg cs da de el en es et fi fr ga hr hu it lt lv mt nl pl pt ro sk sl sv".split())  # noqa: SIM905


def corpus_of(leaf: str) -> str:
    corpus = leaf.split("/")[0]
    return f"{corpus}-ast" if corpus == "yodas-granary" and leaf.endswith("/ast") else corpus


def read_leaf(args: tuple[str, str, str, bool]) -> tuple[str, dict]:
    """``(leaf, {(lang, model): (wer, cer, seconds, empty)})`` of the leaf's scored rows."""
    leaf, asr_root, stats_root, fold = args
    parquet = Path(asr_root) / leaf / "asr_wer.parquet"
    stats = Path(stats_root) / leaf / "cuts.parquet"
    table = pq.read_table(parquet, columns=["asr_status", "asr_wer", "asr_cer", "asr_model", "asr_lang", "asr_text"])
    durations = pq.read_table(stats, columns=["duration_sec"]).column(0).to_numpy()
    if len(durations) != table.num_rows:
        raise ValueError(f"{leaf}: {table.num_rows} scored rows, {len(durations)} stats rows")
    scored = np.array(pc.equal(table["asr_status"], "scored").combine_chunks().to_numpy(zero_copy_only=False))
    wer = table["asr_wer"].to_numpy().astype(np.float32)
    cer = table["asr_cer"].to_numpy().astype(np.float32)
    text = pc.utf8_trim_whitespace(pc.fill_null(table["asr_text"], ""))
    empty = np.asarray(pc.equal(pc.utf8_length(text), 0).combine_chunks().to_numpy(zero_copy_only=False))
    lang = np.asarray(table["asr_lang"].combine_chunks().to_numpy(zero_copy_only=False), dtype=object)
    model = np.asarray(table["asr_model"].combine_chunks().to_numpy(zero_copy_only=False), dtype=object)
    scored &= ~np.isnan(cer)  # a scored row without a score (empty reference) counts nowhere
    if fold and set(lang[scored]) & set(wer_norm.FOLDS):
        refs = pq.read_table(stats, columns=["text"]).column(0).to_pylist()
        hyps = table["asr_text"].to_pylist()
        for i in np.flatnonzero(scored & ~np.isnan(wer)):
            if lang[i] in wer_norm.FOLDS:
                wer[i] = wer_norm.refold_wer(float(wer[i]), refs[i], hyps[i], lang[i])
    out = {}
    for la in set(lang[scored]):
        for mo in set(model[scored & (lang == la)]):
            m = scored & (lang == la) & (model == mo)
            name = "seamless" if "seamless" in mo else "parakeet"
            out[(la, name)] = (wer[m], cer[m], durations[m], empty[m])
    return leaf, out


def summary(wer: np.ndarray, cer: np.ndarray, sec: np.ndarray, empty: np.ndarray, quantiles: tuple) -> dict:
    words = wer[~np.isnan(wer)]  # no WER for languages written without spaces: CER only
    return {
        "n": int(len(cer)),
        "h": round(float(sec.sum()) / 3600, 1),
        "cq": [round(float(q), 3) for q in np.quantile(cer, quantiles)],
        "wq": [round(float(q), 3) for q in np.quantile(words, quantiles)] if len(words) else None,
        "z": round(float((cer == 0).mean()), 4),
        "e": round(float(empty.mean()), 4),
    }


def histograms(values: np.ndarray, sec: np.ndarray, metric: str) -> dict:
    ok = ~np.isnan(values)
    if not ok.any():
        return {}
    values, sec = values[ok], sec[ok]
    idx = np.clip((values / np.float32(STEP)).astype(int), 0, BINS)
    return {
        f"{metric}_n": [int(x) for x in np.bincount(idx, minlength=BINS + 1)],
        f"{metric}_h": [round(float(x), 2) for x in np.bincount(idx, weights=sec, minlength=BINS + 1) / 3600],
    }


def build(asr_root: Path, stats_root: Path, fold: bool, like: dict | None, jobs: int) -> dict:
    leaves = sorted(
        str(Path(d).relative_to(asr_root))
        for d, _, files in os.walk(asr_root, followlinks=True)
        if "asr_wer.parquet" in files
    )
    if like is not None:
        corpora = {g["ds"] for g in like["groups"]}
        leaves = [leaf for leaf in leaves if corpus_of(leaf) in corpora]
    leaves = [leaf for leaf in leaves if corpus_of(leaf) not in TRAIN_ONLY or leaf.split("/")[-1] == "train"]
    parts: dict[tuple[str, str, str], list] = defaultdict(list)
    args = [(leaf, str(asr_root), str(stats_root), fold) for leaf in leaves]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for leaf, groups in pool.map(read_leaf, args):
            for (lang, model), arrays in groups.items():
                parts[(corpus_of(leaf), lang, model)].append(arrays)
    data = {key: [np.concatenate(x) for x in zip(*value)] for key, value in parts.items()}
    keys = [(g["ds"], g["lang"], g["model"]) for g in like["groups"]] if like else sorted(data)
    missing = [k for k in keys if k not in data]
    if missing:
        raise ValueError(f"no scored rows for {missing}")
    groups = []
    for ds, lang, model in keys:
        wer, cer, sec, empty = data[(ds, lang, model)]
        group = (
            {"ds": ds, "lang": lang, "model": model}
            | summary(wer, cer, sec, empty, GROUP_Q)
            | histograms(cer, sec, "cer")
            | histograms(wer, sec, "wer")
        )
        if like is not None:  # a few groups of the existing file carry fewer keys (FalAR: no quantiles)
            group = {k: group[k] for k in like["groups"][len(groups)]}
        if fold and like is not None and lang not in wer_norm.FOLDS:
            group = like["groups"][len(groups)]
        groups.append(group)
    out = {"bins": BINS, "step": STEP}
    for section, langs in (("datasets", None), ("datasets_eu", EU)):
        by_corpus: dict[str, list] = defaultdict(list)
        for key in data:  # every (language, recognizer) read, also those too small to be listed as a group
            if langs is None or key[1] in langs:
                by_corpus[key[0]].append(data[key])
        order = list(like[section]) if like else sorted(by_corpus)
        out[section] = {ds: summary(*[np.concatenate(x) for x in zip(*by_corpus[ds])], CORPUS_Q) for ds in order}
    out["groups"] = groups
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asr_root", type=Path, required=True)
    ap.add_argument("--stats_root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--like", type=Path, help="existing histogram file: same groups, same order")
    ap.add_argument("--fold", action="store_true", help="apply infra/wer_norm.py to the WER")
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()
    like = json.loads(args.like.read_text()) if args.like else None
    out = build(args.asr_root, args.stats_root, args.fold, like, args.jobs)
    args.out.write_text(json.dumps(out))
    print(f"{len(out['groups'])} groups -> {args.out}")


if __name__ == "__main__":
    main()
