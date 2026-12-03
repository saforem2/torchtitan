# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fetch immutable MCQ input files. Enforce the SHA-256 recorded in manifest.json."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text())
raw = root / "raw"
benchmark = root / "mmlu-exclusion"
raw.mkdir(exist_ok=True)
benchmark.mkdir(exist_ok=True)

sources = manifest["sources"]
jobs = [
    (raw / item["file"], item["url"], item["sha256"])
    for source in sources.values()
    for item in source["splits"].values()
]
dataset_url = "https://huggingface.co/datasets/cais/mmlu"
revision = "c30699e8356da336a370243923dbaf21066bb9fe"
jobs.extend(
    (
        benchmark / f"{split}.parquet",
        f"{dataset_url}/resolve/{revision}/all/{split}-00000-of-00001.parquet",
        digest,
    )
    for split, digest in manifest["mmlu_exclusion_sha256"].items()
)


def download(job):
    path, url, expected = job
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            data = response.read()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(
            f"{path.name} hash mismatch. Expected {expected}, got {actual}"
        )
    if not path.exists():
        staging = path.with_suffix(".tmp")
        staging.write_bytes(data)
        staging.replace(path)


def main():
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(download, jobs))
    (raw / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")


if __name__ == "__main__":
    main()
