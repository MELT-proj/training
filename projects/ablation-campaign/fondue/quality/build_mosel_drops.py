#!/usr/bin/env python3
"""The VoxPopuli-Mosel cuts Fondue's clean mix leaves out, and the hours they held.

Two inputs, both audits of nyx's copies of the Mosel manifests (stats rows are in manifest
order, checked here against the WER array's cut-id md5):

* text hygiene (audit A2c): one ``<lang>.parquet`` of per-cut flags, in manifest order. A cut
  is dropped for speech in another language or script, a stock thank-you on a long cut, a
  repetition loop, a length outlier, or a credit/boilerplate text of fewer than 15 words.
  Longer boilerplate cuts hold real speech around the credit; stripping it needs a text
  rewrite, so they are kept.
* evaluation contamination (audit E0b): the cuts holding VoxPopuli dev/test speech.

Writes the cut-id list the ``not_in_file`` cut filter reads (flagged cuts that the loosest
Mosel WER bound, 0.30, would still admit, plus every contaminated cut), a parquet of every
flagged cut with its reasons, and ``mosel_drop_dist.json``: the listed hours and cuts per
language in the WER bins of ``mosel_wer_dist.json``, which the builder subtracts. Re-run it if
a Mosel bound is ever raised above 0.30: the list only covers cuts below it.

``--drop-leaf`` languages (mt) leave the mix whole and are not listed.

    python build_mosel_drops.py --flags <a2c/work/flags> --medians <a2c/work/medians.json> \\
        --contaminated <e0b/mosel_drop_list.parquet> --stats_root <shar-stats> \\
        --scores_root <shar-asr-scores> --out_dir <lists> --dist mosel_drop_dist.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


STEP, BINS, SCALE, NULL = 0.05, 30, 10_000, 65_535
KEEP_BELOW = 3_000  # u16: the loosest Mosel bound admits WER <= 0.2999, and unscored cuts
STRIP_MIN_WORDS = 15
LIST_NAME = "voxpopuli_mosel_drop_ids.txt"
CLASSES = ("other_language", "boilerplate", "stock_phrase", "loop", "length_outlier", "eval_contamination")


def classify(flags: dict[str, np.ndarray], median_wps: float) -> dict[str, np.ndarray]:
    """A2c's drop classes (``a2c/scripts/08_tables.py``) from a language's flag columns."""
    n, dur = flags["n_words"], flags["duration_sec"]
    wps = n / dur
    boiler, loop = flags["boiler"].astype(bool), flags["loop"].astype(bool)
    other = ((flags["other_lang"] != "") | flags["wrong_script"].astype(bool)) & ~boiler
    short = (n > 0) & (dur >= 8) & (wps < 0.25 * median_wps)
    long = (dur >= 5) & ((wps > 2.2 * median_wps) | (flags["n_chars"] / dur > 30))
    strip = boiler & (n >= STRIP_MIN_WORDS) & ~loop
    return {
        "other_language": other,
        "boilerplate": boiler & ~strip,
        "stock_phrase": flags["stock"].astype(bool),
        "loop": loop,
        "length_outlier": (n == 0) | short | long,
    }


def one_language(args: tuple) -> tuple[str, dict, list[str], pa.Table]:
    lang, flags_dir, median_wps, contaminated, stats_root, scores_root = args
    rel = f"voxpopuli_mosel/{lang}/train"
    columns = "cut_id duration_sec n_words n_chars boiler stock loop other_lang wrong_script".split()  # noqa: SIM905
    table = pq.read_table(Path(flags_dir) / f"{lang}.parquet", columns=columns)
    flags = {c: table.column(c).to_numpy(zero_copy_only=False) for c in columns}
    ids = table.column("cut_id").to_pylist()
    stats = pq.read_table(Path(stats_root) / rel / "cuts.parquet", columns=["cut_id"]).column(0).to_pylist()
    wer = np.load(Path(scores_root) / rel / "wer.u16.npy")
    meta = json.loads((Path(scores_root) / rel / "meta.json").read_text())
    md5 = hashlib.md5("\n".join(ids).encode()).hexdigest()
    if stats != ids or len(wer) != len(ids) or md5 != meta["cut_ids_md5"]:
        raise ValueError(f"{lang}: flags, stats and WER array are not the same rows")
    classes = classify(flags, median_wps)
    leaked = np.fromiter((i in contaminated for i in ids), bool, len(ids))
    if int(leaked.sum()) != len(contaminated):
        raise ValueError(f"{lang}: {len(contaminated)} contaminated ids, {int(leaked.sum())} found")
    classes["eval_contamination"] = leaked
    flagged = np.logical_or.reduce([classes[c] for c in CLASSES])
    admitted = (wer == NULL) | (wer < KEEP_BELOW)
    listed = flagged & (admitted | leaked)

    dur = flags["duration_sec"]
    scored = wer != NULL
    idx = np.minimum((wer / SCALE / STEP).astype(int), BINS - 1)  # as quality/mosel_stats.py bins
    pick = listed & scored

    def hours_of(mask: np.ndarray) -> dict:
        return {
            "constant": float(dur[mask & admitted].sum() / 3600),
            "anneal": float(dur[mask & ((wer == NULL) | (wer < 1_000))].sum() / 3600),
            "all": float(dur[mask].sum() / 3600),
        }

    # overlapping classes are attributed once, in the order of CLASSES with contamination first
    seen = np.zeros(len(ids), bool)
    exclusive = {}
    for c in ("eval_contamination", *CLASSES[:-1]):
        exclusive[c] = hours_of(classes[c] & ~seen)
        seen |= classes[c]
    dist = {
        "lang": lang,
        "cuts": int(listed.sum()),
        "unscored": int((listed & ~scored).sum()),
        "wer_h": [float(x) for x in np.bincount(idx[pick], weights=dur[pick] / 3600, minlength=BINS)],
        "wer_n": [int(x) for x in np.bincount(idx[pick], minlength=BINS)],
        "rules": {c: hours_of(classes[c]) for c in CLASSES},
        "rules_exclusive": exclusive,
        "listed": hours_of(listed),
    }
    rows = np.flatnonzero(flagged)
    detail = pa.table(
        {
            "lang": [lang] * len(rows),
            "cut_id": [ids[i] for i in rows],
            "row": pa.array(rows, pa.int64()),
            "duration_sec": pa.array(dur[rows], pa.float64()),
            "wer_u16": pa.array(wer[rows], pa.uint16()),
            "listed": pa.array(listed[rows]),
            **{c: pa.array(classes[c][rows]) for c in CLASSES},
        }
    )
    return lang, dist, [ids[i] for i in np.flatnonzero(listed)], detail


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flags", type=Path, required=True)
    ap.add_argument("--medians", type=Path, required=True)
    ap.add_argument("--contaminated", type=Path, required=True)
    ap.add_argument("--stats_root", type=Path, required=True)
    ap.add_argument("--scores_root", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--dist", type=Path, required=True)
    ap.add_argument("--drop-leaf", nargs="*", default=["mt"])
    args = ap.parse_args()
    medians = json.loads(args.medians.read_text())
    leak = pq.read_table(args.contaminated, columns=["lang", "cut_id"]).to_pylist()
    by_lang: dict[str, set[str]] = {}
    for row in leak:
        by_lang.setdefault(row["lang"], set()).add(row["cut_id"])
    langs = sorted(set(medians) - set(args.drop_leaf))
    if set(by_lang) - set(langs):
        raise ValueError(f"contaminated cuts in languages without flags: {sorted(set(by_lang) - set(langs))}")
    jobs = [
        (lang, args.flags, medians[lang], by_lang.get(lang, set()), args.stats_root, args.scores_root) for lang in langs
    ]
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(one_language, jobs))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ids = [i for _, _, listed, _ in results for i in listed]
    if len(set(ids)) != len(ids):
        raise ValueError("cut ids repeat: an id list would drop more than the flagged cuts")
    (args.out_dir / LIST_NAME).write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")
    pq.write_table(pa.concat_tables([d for *_, d in results]), args.out_dir / "mosel_flagged_cuts.parquet")
    args.dist.write_text(json.dumps([d for _, d, _, _ in results], indent=1) + "\n")
    total = {k: sum(d["listed"][k] for _, d, _, _ in results) for k in ("constant", "anneal", "all")}
    print(f"{len(ids)} ids -> {args.out_dir / LIST_NAME}; listed hours {({k: round(v, 1) for k, v in total.items()})}")
    for c in CLASSES:
        print(c, {k: round(sum(d["rules"][c][k] for _, d, _, _ in results), 1) for k in ("constant", "anneal", "all")})


if __name__ == "__main__":
    main()
