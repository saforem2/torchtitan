# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Build balanced four-choice MCQ sets from the files pinned in raw/sources.json."""
import argparse
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq

SEED = 92859
SOURCES = {
    "arc_challenge": "science",
    "arc_easy": "science",
    "math": "quantitative",
    "csqa": "commonsense",
    "cosmos": "social_reasoning",
    "codah": "source_held_out",
}
LABEL_REFERENCE = re.compile(
    r"\b(?:all|none|both|any|neither|some|most)\s+(?:of\s+)?(?:the\s+)?(?:above|below|these|those|other choices|the options)\b"
    r"|\b(?:choices?|options?|answers?)\s+(?:[A-E]|[1-8])(?:\b|\s*[.)])"
    r"|\b[A-E]\s*(?:and|or|&)\s*[A-E]\b"
    r"|\b(?:the\s+)?(?:first|second|third|fourth|last)\s+(?:answer|option|choice)\b"
    r"|\b(?:statement|statements)\s+(?:[IVX]+|[1-8])\b"
    r"|\b(?:figure|image|diagram|chart|table|graph|picture)\s+(?:above|below|shown)\b"
    r"|\b(?:except|not listed)\s+(?:the\s+)?(?:choices|options)\b",
    flags=re.I,
)


def canonical(text):
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def ngrams(words, size=4):
    return set(zip(*(words[i:] for i in range(size))))


class DuplicateIndex:
    def __init__(self):
        self.verbatim = set()
        self.fourgrams = defaultdict(set)
        self.records = []

    def add(self, text):
        words = canonical(text)
        if words in self.verbatim:
            return
        self.verbatim.add(words)
        if len(words) < 7:
            return
        grams = ngrams(words)
        idx = len(self.records)
        self.records.append(grams)
        for gram in grams:
            self.fourgrams[gram].add(idx)

    def match(self, text):
        words = canonical(text)
        if words in self.verbatim:
            return "exact"
        if len(words) < 7:
            return None
        grams = ngrams(words)
        overlap = Counter()
        for gram in grams:
            overlap.update(self.fourgrams.get(gram, ()))
        for i, common in overlap.items():
            old_len = len(self.records[i])
            if common / (len(grams) + old_len - common) >= 0.65:
                return "near"
            if common >= 8 and common / min(len(grams), old_len) >= 0.85:
                return "near"
        return None


def parquets(path):
    return pq.read_table(path).to_pylist()


def convert(source, split, index, row):
    if source in ("arc_easy", "arc_challenge", "csqa"):
        stem = row["question"]
        choices = row["choices"]["text"]
        labels = row["choices"]["label"]
        if row["answerKey"] not in labels or len(choices) not in (4, 5):
            return None, "invalid_labels_or_count"
        answer = labels.index(row["answerKey"])
    elif source == "cosmos":
        stem = row["context"].strip() + "\n\n" + row["question"].strip()
        choices = [row[f"answer{i}"] for i in range(4)]
        answer = row["label"]
    elif source == "math":
        stem = row["Problem"]
        parts = re.split(r"(?:^|,\s*)([a-e])\s*\)\s*", row["options"].strip())
        if (
            len(parts) != 11
            or parts[0]
            or parts[1::2] != list("abcde")
            or row["correct"] not in "abcde"
            or len(row["correct"]) != 1
        ):
            return None, "unparsed_math"
        choices = parts[2::2]
        answer = "abcde".index(row["correct"])
    elif source == "codah":
        stem = row["question_propmt"]
        choices = row["candidate_answers"]
        answer = row["correct_answer_idx"]
    else:
        raise ValueError(source)
    stem = stem.strip()
    choices = [c.strip() for c in choices]
    identity = f"{source}:{split}:{row.get('id', index)}"
    if (
        not stem
        or not all(choices)
        or not 0 <= answer < len(choices)
        or len(set(map(canonical, choices))) != len(choices)
    ):
        return None, "invalid_or_duplicate_options"
    if len(stem) > 2000 or any(len(c) > 600 for c in choices):
        return None, "overlength"
    # Reject any position-referential question. An unambiguous wrong
    # none-of-the-above option can be the removed distractor of a 5-option item.
    if LABEL_REFERENCE.search(stem):
        return None, "relative_stem"
    relative = [i for i, c in enumerate(choices) if LABEL_REFERENCE.search(c)]
    if answer in relative or len(relative) > 1 or (relative and len(choices) == 4):
        return None, "relative_option"
    if len(choices) == 5:
        wrong = [i for i in range(5) if i != answer]
        drop = (
            relative[0]
            if relative
            else random.Random(identity + str(SEED)).choice(wrong)
        )
        choices.pop(drop)
        answer -= int(drop < answer)
    if len(choices) != 4:
        return None, "invalid_option_count"
    return (
        dict(
            id=identity,
            source=source,
            domain=SOURCES[source],
            question=stem,
            choices=choices,
            answer=answer,
        ),
        None,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mmlu-dir",
        type=Path,
        required=True,
        help="Directory containing all/test.parquet and all/dev.parquet",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    raw = root / "raw"
    sources = json.loads((raw / "sources.json").read_text())
    exclusion = DuplicateIndex()
    benchmark_count = {}
    benchmark_hash = {}
    for split in ("dev", "test"):
        path = args.mmlu_dir / f"{split}.parquet"
        rows = parquets(path)
        benchmark_count[split] = len(rows)
        benchmark_hash[split] = sha256(path.read_bytes()).hexdigest()
        for r in rows:
            exclusion.add(r["question"])
    assert benchmark_count == {"dev": 285, "test": 14042}, benchmark_count
    accepted = defaultdict(Counter)
    rejected = defaultdict(Counter)
    valid = DuplicateIndex()
    train = DuplicateIndex()
    validation = []
    train_rows = []
    for split in ("validation", "train"):
        for source, spec in sources.items():
            # CODAH as a whole is an independent source, even though the
            # dataset repo labels its combined file train.
            actual_split = "train" if source == "codah" else split
            if source == "codah" and split == "train":
                continue
            file = raw / spec["splits"][actual_split]["file"]
            spec["splits"][actual_split]["sha256"] = sha256(
                file.read_bytes()
            ).hexdigest()
            rows = parquets(file)
            key = source + ":" + split
            spec["splits"][actual_split]["rows"] = len(rows)
            permutation = list(range(len(rows)))
            random.Random(f"{SEED}:{source}:{split}").shuffle(permutation)
            train_quota = {
                "arc_challenge": 900,
                "arc_easy": 1900,
                "math": 2800,
                "csqa": 2800,
                "cosmos": 2800,
            }
            valid_quota = 160 if source == "codah" else 64
            limit = valid_quota if split == "validation" else train_quota[source]
            for i in permutation:
                r, reason = convert(source, actual_split, i, rows[i])
                if reason:
                    rejected[key][reason] += 1
                    continue
                match = exclusion.match(r["question"])
                if not match and source == "cosmos":
                    match = exclusion.match(rows[i]["question"])
                if match:
                    rejected[key]["mmlu_" + match] += 1
                    continue
                if split == "train" and (match := valid.match(r["question"])):
                    rejected[key]["validation_" + match] += 1
                    continue
                index = train if split == "train" else valid
                if match := index.match(r["question"]):
                    rejected[key]["internal_" + match] += 1
                    continue
                index.add(r["question"])
                if accepted[key]["selected"] >= limit:
                    if split == "train":
                        break
                    # Record the remainder of each eligible official validation
                    # split for excluding it from training as well.
                    continue
                if source == "codah":
                    r["validation_role"] = "source_held_out"
                elif split == "validation":
                    r["validation_role"] = "same_source_validation"
                (validation if split == "validation" else train_rows).append(r)
                accepted[key]["selected"] += 1
            print(key, accepted[key]["selected"], dict(rejected[key]), flush=True)
    random.Random(SEED).shuffle(train_rows)
    random.Random(SEED + 1).shuffle(validation)
    assert len({r["id"] for r in train_rows + validation}) == len(train_rows) + len(
        validation
    )
    assert all(
        len(r["choices"]) == 4 and 0 <= r["answer"] < 4 for r in train_rows + validation
    )
    metadata = {
        "seed": SEED,
        "sources": sources,
        "mmlu_exclusion_rows": benchmark_count,
        "mmlu_exclusion_sha256": benchmark_hash,
        "normalization": (
            "NFKC + casefold + Unicode words. Exact and word-4-gram near duplicates removed. "
            "For >=7 words, require Jaccard >=0.65, or containment >=0.85 with >=8 matching "
            "unique 4-grams. This finds lexical overlap only."
        ),
        "choice_count": (
            "Four options. If the original has five options, strip one deterministic "
            "distractor while preserving the correct answer. A single position-relative "
            "distractor is removed where possible. Reject position-dependent questions and "
            "choices, duplicates, excessive lengths, and invalid answer keys."
        ),
        "context": "Cosmos QA includes the source passage before the question.",
        "validation_roles": (
            "64 per official source split (320 total) plus 160 CODAH questions as source-"
            "held-out. CODAH is absent from SFT."
        ),
        "accepted": accepted,
        "examined_and_rejected": rejected,
        "train_by_domain": Counter(r["domain"] for r in train_rows),
        "validation_by_source": Counter(r["source"] for r in validation),
    }
    (root / "data.json").write_text(
        json.dumps(
            {"train": train_rows, "validation": validation, "metadata": metadata},
            ensure_ascii=False,
        )
        + "\n"
    )
    (root / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        "total",
        len(train_rows),
        len(validation),
        metadata["train_by_domain"],
        flush=True,
    )


if __name__ == "__main__":
    main()
