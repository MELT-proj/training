#!/usr/bin/env python3
"""Put the lost Greek final sigma back into pseudo-labelled text (VoxPopuli-Mosel el).

The Mosel el labels have mostly lost the word-final sigma (U+03C2) without writing anything in
its place. This appends it to a word when the word with it is common and the word without it is
rare in clean Greek text: ``count(w + sigma) >= 5`` and ``> 10 * count(w)``. Measured on FLEURS
with every final sigma removed (audit A2c): recall 43 %, precision 99.5 %. The misses are mostly
pairs where both forms are words (the article with and without it), which a word list cannot
tell apart.

The script writes a repaired COPY of the text, one row per input row (``cut_id``, ``text``,
``n_restored``); it changes no manifest.

TODO: nothing trains on this yet. The loader takes a cut's text from its manifest (the
supervision, or the ``custom`` field a leaf's ``text_field`` tag names) and has no override file,
so using the repair needs a new Mosel el leaf whose manifests carry it (e.g.
``custom.el_sigma_text``) and ``text_field`` set to that. A Greek language model restricted to
appending the sigma could recover the rest; decide which repair to use before rewriting shards.

    python infra/restore_el_sigma.py --clean fleurs.parquet cv22.parquet yodas3.parquet \\
        --input .../shar-stats/voxpopuli_mosel/el/train/cuts.parquet --out el_text_restored.parquet
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path


FINAL, MEDIAL = "\u03c2", "\u03c3"
MIN_COUNT, MIN_RATIO = 5, 10
WORD = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)*")
GREEK = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")


def word_counts(texts: Iterable[str | None]) -> Counter:
    """Lower-cased word counts of clean text."""
    counts: Counter = Counter()
    for text in texts:
        counts.update(WORD.findall(unicodedata.normalize("NFC", text or "").lower()))
    return counts


def restore_final_sigma(text: str, vocab: Mapping[str, int]) -> tuple[str, int]:
    """``(text in NFC with final sigmas appended, how many were)``; nothing else changes."""
    added = 0

    def fix(match: re.Match) -> str:
        nonlocal added
        word = match[0]
        low = word.lower()
        if not GREEK.search(low) or low.endswith((FINAL, MEDIAL)):
            return word
        with_sigma = vocab.get(low + FINAL, 0)
        if with_sigma < MIN_COUNT or with_sigma <= MIN_RATIO * vocab.get(low, 0):
            return word
        added += 1
        return word + ("\u03a3" if len(word) > 1 and word.isupper() else FINAL)

    out = WORD.sub(fix, unicodedata.normalize("NFC", text))
    return out, added


def main() -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", type=Path, nargs="+", required=True, help="parquets of clean Greek text (column `text`)")
    ap.add_argument("--input", type=Path, required=True, help="parquet with columns cut_id, text")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    vocab: Counter = Counter()
    for path in args.clean:
        vocab.update(word_counts(pq.read_table(path, columns=["text"]).column(0).to_pylist()))
    table = pq.read_table(args.input, columns=["cut_id", "text"])
    fixed = [restore_final_sigma(t or "", vocab) for t in table.column("text").to_pylist()]
    counts = [n for _, n in fixed]
    pq.write_table(
        pa.table({"cut_id": table["cut_id"], "text": [t for t, _ in fixed], "n_restored": pa.array(counts, pa.int32())}),
        args.out,
        compression="zstd",
    )
    print(f"{len(fixed)} rows, {sum(n > 0 for n in counts)} changed, {sum(counts)} sigmas restored -> {args.out}")


if __name__ == "__main__":
    main()
