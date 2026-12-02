# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Measure four-choice calibration from paired AGPT evaluation score files."""

import argparse
import json
import math
from pathlib import Path


def probabilities(scores):
    if len(scores) != 4 or not all(map(math.isfinite, scores)):
        raise ValueError("Expected four finite candidate scores")
    maximum = max(scores)
    weights = [math.exp(score - maximum) for score in scores]
    total = sum(weights)
    return [weight / total for weight in weights], maximum + math.log(total)


def summarize(rows, scores_for, num_bins=10):
    """Report calibration with fixed equal-width top-confidence bins."""
    bins = [[] for _ in range(num_bins)]
    brier = nll = 0.0
    for row in rows:
        scores = scores_for(row)
        p, log_partition = probabilities(scores)
        gold = row["gold"]
        if gold not in range(4):
            raise ValueError(f"Invalid gold choice for {row['key']}")
        winner = max(range(4), key=p.__getitem__)
        confidence = p[winner]
        bins[min(int(confidence * num_bins), num_bins - 1)].append(
            (confidence, winner == gold)
        )
        brier += sum((prob - (i == gold)) ** 2 for i, prob in enumerate(p))
        nll += log_partition - scores[gold]

    if not rows:
        raise ValueError("Expected nonempty evaluation")
    details = []
    weighted_error = 0.0
    for i, bucket in enumerate(bins):
        if bucket:
            mean_confidence = sum(c for c, _ in bucket) / len(bucket)
            accuracy = sum(hit for _, hit in bucket) / len(bucket)
            weighted_error += len(bucket) * abs(mean_confidence - accuracy)
            details.append(
                dict(
                    lower=i / num_bins,
                    upper=(i + 1) / num_bins,
                    count=len(bucket),
                    confidence=mean_confidence,
                    accuracy=accuracy,
                )
            )
    return dict(
        n=len(rows),
        accuracy=sum(hit for b in bins for _, hit in b) / len(rows),
        nll=nll / len(rows),
        multiclass_brier=brier / len(rows),
        top_label_ece=weighted_error / len(rows),
        confidence_bins=details,
    )


def evaluate(artifact):
    letters, texts = artifact["letters"], artifact["text"]
    identities = [(r["key"], r["gold"]) for r in letters]
    if len({key for key, _ in identities}) != len(letters):
        raise ValueError("Duplicate question IDs in letter results")
    if identities != [(r["key"], r["gold"]) for r in texts]:
        raise ValueError("Letter and text IDs or gold choices differ")
    return {
        "original_letters": summarize(letters, lambda r: r["logits"][0]),
        "raw_answer_text": summarize(texts, lambda r: r["loglikelihoods"]),
        "per_token_answer_text": summarize(
            texts,
            lambda r: [
                score / length
                for score, length in zip(
                    r["loglikelihoods"], r["n_tokens"], strict=True
                )
            ],
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(json.loads(args.scores.read_text())), indent=2))


if __name__ == "__main__":
    main()
