#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Prepare immutable OLMo2-tokenized, complete-example midtraining pools.

CPU only. No model imports, weights, training, remote-code execution, or Hub
listing. Mandatory evaluation guards are read in full; source processing is
bounded explicitly. New output directories only, never overwrite a corpus.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import re
import tempfile
import unicodedata
import urllib.request

TOKENIZER_SHA256 = "73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca"
TOKENIZER_CONFIG_SHA256 = "91c69c665697785ace4ec7dbd159e1839bc9bb5033ab05a56bb0547521dc9ab0"
EOS_ID = 100257
PAD_ID = 100277
CONTEXT = 4096
CAPACITY = 4095
GSM_REV = "740312add88f781978c0658806c59bc2815b9866"
MMLU_REV = "c30699e8356da336a370243923dbaf21066bb9fe"
SUBJECTS = "abstract_algebra anatomy astronomy business_ethics clinical_knowledge college_biology college_chemistry college_computer_science college_mathematics college_medicine college_physics computer_security conceptual_physics econometrics electrical_engineering elementary_mathematics formal_logic global_facts high_school_biology high_school_chemistry high_school_computer_science high_school_european_history high_school_geography high_school_government_and_politics high_school_macroeconomics high_school_mathematics high_school_microeconomics high_school_physics high_school_psychology high_school_statistics high_school_us_history high_school_world_history human_aging human_sexuality international_law jurisprudence logical_fallacies machine_learning management marketing medical_genetics miscellaneous moral_disputes moral_scenarios nutrition philosophy prehistory professional_accounting professional_law professional_medicine professional_psychology public_relations security_studies sociology us_foreign_policy virology world_religions".split()
# These aliases match the installed campaign lm_eval task definitions.
GUARDS = [
    ("gsm8k", "openai/gsm8k", GSM_REV, "test", 1319, ["main/test-00000-of-00001.parquet"]),
    ("mmlu", "cais/mmlu", MMLU_REV, "test", 14042, [f"{s}/test-00000-of-00001.parquet" for s in SUBJECTS]),
    ("arc_easy", "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "test", 2376, ["ARC-Easy/test-00000-of-00001.parquet"]),
    ("arc_challenge", "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "test", 1172, ["ARC-Challenge/test-00000-of-00001.parquet"]),
    ("hellaswag", "Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", "validation", 10042, ["data/validation-00000-of-00001.parquet"]),
    ("piqa", "baber/piqa", "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1", "validation", 1838, ["piqa_validation.parquet"]),
    ("winogrande", "allenai/winogrande", "01e74176c63542e6b0bcb004dcdea22d94fb67b5", "validation", 1267, ["winogrande_xl/validation-00000-of-00001.parquet"]),
    ("boolq", "aps/super_glue", "3de24cf8022e94f4ee4b9d55a6f539891524d646", "validation", 3270, ["boolq/validation-00000-of-00001.parquet"]),
]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def grams(text):
    words = normalize(text).split()
    for i in range(len(words) - 12):
        yield text_hash(" ".join(words[i:i + 13]))


def manifest_dir(source_root):
    """Evaluate only the actual MANIFEST_DIR declaration, not training imports."""
    path = Path(source_root) / "torchtitan/experiments/ezpz/hf_manifest.py"
    tree = ast.parse(path.read_text())
    declaration = next(n for n in tree.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "MANIFEST_DIR" for t in n.targets))
    namespace = {"Path": Path, "__file__": str(path.resolve())}
    exec(compile(ast.Module(body=[declaration], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["MANIFEST_DIR"]


def read_manifest(source_root, name):
    path = manifest_dir(source_root) / name
    with gzip.open(path, "rt") as f:
        m = json.load(f)
    if not re.fullmatch(r"[0-9a-f]{40}", m["revision"]) or not m["files"]:
        raise ValueError(f"Invalid pinned source manifest: {path}")
    return path, m


def cache_file(cache, repo, revision, filename, download=False, destination=None):
    path = Path(cache) / ("datasets--" + repo.replace("/", "--")) / "snapshots" / revision / filename
    if path.is_file():
        return path
    if destination is not None:
        path = Path(destination) / repo.replace("/", "--") / revision / filename
        if path.is_file():
            return path
    if not download:
        raise FileNotFoundError(f"Missing mandatory payload: {path}")
    if destination is None:
        raise ValueError("Downloads require --download-dir (never mutate HF cache)")
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"
    # No tokens/terms or trust_remote_code. Any HTTP error aborts, including gates.
    with urllib.request.urlopen(url, timeout=120) as response, path.open("xb") as out:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            out.write(chunk)
    return path


def rows(path, limit=None):
    import pyarrow.parquet as pq
    seen = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
        for row in batch.to_pylist():
            if limit is not None and seen >= limit:
                return
            seen += 1
            yield row


def guard_texts(name, row):
    if name in ("gsm8k", "mmlu", "arc_easy", "arc_challenge"):
        question = row["question"]
        choices = row.get("choices", [])
        if isinstance(choices, dict):
            choices = choices["text"]
        return [question, "Question: " + question + "\nAnswer:"] + [question + " " + x for x in choices]
    if name == "hellaswag":
        def clean(x):
            return re.sub(r"\[.*?\]", "", x.strip().replace(" [title]", ". ")).replace("  ", " ")
        context = row["ctx_a"] + " " + row["ctx_b"].capitalize()
        query = clean(row["activity_label"] + ": " + context)
        return [row["ctx"], context, query] + [query + " " + clean(x) for x in row["endings"]]
    if name == "piqa":
        return [row["goal"], "Question: " + row["goal"] + "\nAnswer:", row["goal"] + " " + row["sol1"], row["goal"] + " " + row["sol2"]]
    if name == "winogrande":
        sentence = row["sentence"]
        return [sentence, sentence.replace("_", row["option1"]), sentence.replace("_", row["option2"])]
    if name == "boolq":
        return [row["question"], row["passage"], row["passage"] + "\nQuestion: " + row["question"] + "?\nAnswer:"]
    raise ValueError(name)


class Decontaminator:
    def __init__(self):
        self.exact = set()
        self.ngrams = set()
        self.short_lengths = set()

    def add(self, text):
        norm = normalize(text)
        if not norm:
            raise ValueError("Empty benchmark prompt")
        self.exact.add(text_hash(norm))
        self.ngrams.update(grams(text))
        length = len(norm.split())
        if length < 13:
            self.short_lengths.add(length)

    def contaminated(self, question, solution):
        question_norm, solution_norm = normalize(question), normalize(solution)
        combined = question_norm + " " + solution_norm
        for norm in (question_norm, solution_norm, combined):
            if text_hash(norm) in self.exact:
                return "exact_normalized"
        words = combined.split()
        for i in range(len(words) - 12):
            if text_hash(" ".join(words[i:i + 13])) in self.ngrams:
                return "13gram"
        for size in self.short_lengths:
            for i in range(len(words) - size + 1):
                if text_hash(" ".join(words[i:i + size])) in self.exact:
                    return "embedded_exact_normalized"
        return None


def load_guards(args):
    detector = Decontaminator()
    audits = []
    for name, repo, revision, split, expected, files in GUARDS:
        count = 0
        prompt_hashes = []
        payloads = []
        for filename in files:
            path = cache_file(args.hf_cache, repo, revision, filename, args.download, args.download_dir)
            payloads.append({"path": str(path), "sha256": digest(path)})
            for row in rows(path):
                count += 1
                texts = guard_texts(name, row)
                if not all(isinstance(x, str) and normalize(x) for x in texts):
                    raise ValueError(f"Malformed {name} evaluation row")
                for text in texts:
                    detector.add(text)
                    prompt_hashes.append(text_hash(normalize(text)))
        if count != expected:
            raise ValueError(f"Incomplete {name}/{split}: {count}, expected {expected}")
        audits.append({"name": name, "repo": repo, "revision": revision, "split": split,
                       "rows": count, "files": payloads,
                       "normalized_prompt_sha256": text_hash("\n".join(sorted(set(prompt_hashes))))})
    return detector, audits


def arithmetic(expression):
    expression = expression.replace(",", "").strip()
    if len(expression) > 256:
        raise ValueError("Long arithmetic expression")
    node = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(node)) > 64:
        raise ValueError("Complex arithmetic expression")
    def evaluate(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return Fraction(str(n.value))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            value = evaluate(n.operand)
            return -value if isinstance(n.op, ast.USub) else value
        if isinstance(n, ast.BinOp):
            left, right = evaluate(n.left), evaluate(n.right)
            if isinstance(n.op, ast.Add): return left + right
            if isinstance(n.op, ast.Sub): return left - right
            if isinstance(n.op, ast.Mult): return left * right
            if isinstance(n.op, ast.Div): return left / right
            if isinstance(n.op, ast.Pow) and right.denominator == 1 and abs(right) <= 8:
                return left ** int(right)
        raise ValueError("Unsupported arithmetic syntax")
    return evaluate(node.body)


def gsm_candidate(row):
    answer = row.get("answer", "")
    if answer.count("####") != 1:
        return None, "missing_final"
    solution, final = answer.split("####")
    annotations = re.findall(r"<<([^<>]+)>>", solution)
    if not annotations:
        return None, "missing_calculation"
    try:
        last = None
        for annotation in annotations:
            if annotation.count("=") != 1:
                return None, "malformed_calculation"
            expression, result = annotation.split("=")
            last = arithmetic(result)
            if arithmetic(expression) != last:
                return None, "incorrect_calculation"
        if arithmetic(final) != last:
            return None, "final_not_last_calculation"
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return None, "unsupported_calculation"
    return {"question": row.get("question", "").strip(),
            "solution": re.sub(r"<<[^<>]+>>", "", solution).strip() + "\nFinal answer: " + final.strip(),
            "source": "gsm8k_train", "domain": "math", "verification": "human_dataset_solution; all calculator annotations exact Fraction equality; final equals last annotation"}, None


def balanced_boxes(text):
    boxes = []
    for match in re.finditer(r"\\boxed\{", text):
        start = match.end()
        depth = 1
        for i in range(start, len(text)):
            if text[i] == "{" and (i == 0 or text[i - 1] != "\\"):
                depth += 1
            elif text[i] == "}" and (i == 0 or text[i - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    boxes.append(text[start:i].strip())
                    break
    return boxes


def openr1_candidates(row):
    arrays = [row.get(k) for k in ("generations", "correctness_math_verify", "is_reasoning_complete")]
    if not all(isinstance(a, list) for a in arrays) or len({len(a) for a in arrays}) != 1:
        return [], "unaligned_verification_fields"
    accepted = []
    for i, (generation, correct, complete) in enumerate(zip(*arrays)):
        if correct is not True or complete is not True or not isinstance(generation, str):
            continue
        if generation.count("<think>") != 1 or generation.count("</think>") != 1:
            continue
        opening, closing = generation.index("<think>"), generation.index("</think>")
        if opening != 0 or closing <= len("<think>"):
            continue
        final_solution = generation[closing + len("</think>"):].strip()
        if not final_solution or not any(balanced_boxes(final_solution)):
            continue
        # Preserve every reasoning and solution character; remove only the
        # upstream delimiter strings, never shorten a chain or keep last box.
        solution = generation[len("<think>"):closing].strip() + "\n\n" + final_solution
        accepted.append({"question": row.get("problem", "").strip(), "solution": solution,
                         "source": "openr1", "domain": "math", "source_id": row.get("uuid"),
                         "generation_index": i,
                         "verification": "publisher correctness_math_verify=true AND is_reasoning_complete=true; final solution boxed; not independently reverified"})
    return accepted, None if accepted else "no_complete_math_verified_generation"


def generated_candidates(count):
    """Finite deterministic tasks with locally checked answers, no external code."""
    for i in range(count):
        a = 17 + (i * 7919) % 100003
        b = 2 + (i * 104729) % 997
        c = 3 + (i * 1543) % 499
        kind = i % 10
        if kind < 3:
            if kind == 0:
                total = (a + b) * c
                assert total == a * c + b * c
                q = f"A laboratory receives {a} sample vials and then {b} more. Each vial contains {c} milliliters. How many milliliters are there in total? Show the calculation."
                s = f"There are {a} + {b} = {a + b} vials. Multiply by the volume per vial: {a + b} * {c} = {total} milliliters.\nFinal answer: {total} milliliters."
            elif kind == 1:
                total = a * b - c
                assert total + c == a * b
                q = f"A warehouse has {a} packages with {b} components in each package. It ships {c} individual components. How many components remain? Show the two calculations."
                s = f"The initial inventory is {a} * {b} = {a * b} components. Subtract the shipment: {a * b} - {c} = {total}.\nFinal answer: {total} components."
            else:
                total = (a + b) * c
                assert total == a * c + b * c
                q = f"A rectangular panel has width {a + b} centimeters and height {c} centimeters. What is its area? Show how the units combine."
                s = f"Area is width times height: {a + b} cm * {c} cm = {total} square centimeters.\nFinal answer: {total} square centimeters."
            domain = "math"
        elif kind < 5:
            if kind == 3:
                seconds, speed = b, c
                distance = speed * seconds
                assert Fraction(distance, seconds) == speed
                q = f"An object moves in a straight line at a constant {speed} meters per second for {seconds} seconds, starting at position {a} meters. What is its final position? Explain using units."
                s = f"Distance is speed times time: {speed} m/s * {seconds} s = {distance} m. Add the initial position: {a} m + {distance} m = {a + distance} m.\nFinal answer: {a + distance} meters."
            else:
                voltage = b * c
                assert Fraction(voltage, b) == c
                q = f"An ideal resistor has resistance {b} ohms and a current of {c} amperes. Using Ohm's law, what voltage is required? Explain the calculation."
                s = f"Ohm's law is V = I * R. Substitute the current and resistance: {c} A * {b} ohms = {voltage} V.\nFinal answer: {voltage} volts."
            domain = "science"
        elif kind < 8:
            if kind == 5:
                values = [a, b, c, a + b, a]
                def sorted_unique(values):
                    return sorted(set(values))
                unique = sorted_unique(values)
                oracle = []
                for value in sorted(values):
                    if not oracle or oracle[-1] != value:
                        oracle.append(value)
                assert unique == oracle
                q = f"Write a Python function returning the sorted unique integers in {values}. Explain the duplicate removal and give the resulting list."
                s = "Use a set to remove duplicate integers, then sort the remaining values.\n```python\ndef sorted_unique(values):\n    return sorted(set(values))\n```\n" + f"For this input, the sorted distinct values are {unique}.\nFinal answer: {unique}"
            elif kind == 6:
                values = [a, b, c, a + b, a]
                def count_even(values):
                    return sum(value % 2 == 0 for value in values)
                result = count_even(values)
                oracle = 0
                for value in values:
                    if (value // 2) * 2 == value:
                        oracle += 1
                assert result == oracle
                q = f"Write a Python function counting the even integers in {values}, including repeated entries. Show which entries are even and return the count."
                s = "An integer is even when its remainder modulo 2 is zero.\n```python\ndef count_even(values):\n    return sum(value % 2 == 0 for value in values)\n```\n" + f"The even entries are {[v for v in values if v % 2 == 0]}.\nFinal answer: {result}"
            else:
                values = [a, b, c, a + b]
                def prefix_sums(values):
                    result, total = [], 0
                    for value in values:
                        total += value
                        result.append(total)
                    return result
                result = prefix_sums(values)
                assert result == [sum(values[:j + 1]) for j in range(len(values))]
                q = f"Implement a Python function returning the cumulative sums of {values}. Explain the running total and give the output."
                s = "Maintain a running total, adding each item and appending the new total.\n```python\ndef prefix_sums(values):\n    result, total = [], 0\n    for value in values:\n        total += value\n        result.append(total)\n    return result\n```\n" + f"The cumulative sums are {result}.\nFinal answer: {result}"
            domain = "code"
        elif kind == 8:
            data = {"sample": f"sample-{a}", "active": bool(b % 2), "batch": c}
            result = json.dumps(data, sort_keys=True, separators=(",", ":"))
            assert json.loads(result) == data
            q = f"Convert this record to compact JSON with alphabetically sorted keys. Return only the JSON. Record: sample = sample-{a}; active = {str(data['active']).lower()}; batch = {c}."
            s, domain = result, "instruction"
        else:
            words = [f"item-{a}", f"item-{b}", f"item-{c}"]
            answer = "\n".join(f"{j + 1}. {word}" for j, word in enumerate(reversed(words)))
            assert [line.split(". ", 1)[1] for line in answer.splitlines()] == words[::-1]
            q = f"Reverse the order of these labels and return a numbered list starting at 1: {', '.join(words)}."
            s, domain = answer, "instruction"
        if kind == 2:
            total = (a + b) * c
            options = [total + 1, total - c, total, total + c]
            position = (i // 10) % 4
            options[2], options[position] = options[position], options[2]
            assert options[position] == total and len(set(options)) == 4
            q += "\nChoose the correct option and explain.\n" + "\n".join(f"{chr(65 + j)}. {value}" for j, value in enumerate(options))
            s += f"\nThe correct option is {chr(65 + position)} ({total})."
        yield {"question": q, "solution": s, "source": "generated_verified", "source_id": i,
               "domain": domain, "verification": "deterministic internal task with arithmetic/algorithm/serialization equality assertions; no external completion executed"}


def encode_candidate(candidate, tokenizer):
    question, solution = candidate["question"], candidate["solution"]
    if not question or not solution or len(question) < 12:
        return None, "empty_or_short_question"
    if any(x in question + solution for x in ("\x00", "\ufffd", "<|", "<start_of_turn>", "<end_of_turn>", "<think>", "</think>", "<answer>", "</answer>")):
        return None, "foreign_envelope_or_special_token"
    lines = [normalize(x) for x in solution.splitlines() if len(normalize(x)) > 80]
    if len(lines) != len(set(lines)):
        return None, "repeated_solution_lines"
    text = f"Question: {question}\nAnswer: {solution}\n"
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if EOS_ID in ids or PAD_ID in ids:
        return None, "embedded_special_token"
    ids.append(EOS_ID)
    if len(ids) > CAPACITY:
        return None, "overlong_complete_example"
    return (text, ids), None


def tokenizer_from_assets(path):
    from tokenizers import Tokenizer
    path = Path(path)
    if digest(path / "tokenizer.json") != TOKENIZER_SHA256 or digest(path / "tokenizer_config.json") != TOKENIZER_CONFIG_SHA256:
        raise ValueError("Tokenizer does not match the exact 4B OLMo2 production assets")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    if tokenizer.get_vocab_size() != 100278 or tokenizer.token_to_id("<|endoftext|>") != EOS_ID or tokenizer.token_to_id("<|pad|>") != PAD_ID:
        raise ValueError("Unexpected OLMo2 vocabulary or boundaries")
    if tokenizer.truncation is not None:
        raise ValueError("Tokenizer has truncation enabled")
    return tokenizer


class PoolWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir()
        self.tokens = (self.path / "tokens.bin").open("xb")
        self.metadata = (self.path / "metadata.jsonl").open("x")
        self.offsets = [0]
        self.lengths = []
        self.sources = Counter()
        self.domains = Counter()

    def append(self, candidate, text, ids, qhash, shash):
        import numpy as np
        array = np.asarray(ids, dtype="<u4")
        self.tokens.write(memoryview(array))
        index = len(self.lengths)
        self.lengths.append(len(ids))
        self.offsets.append(self.offsets[-1] + len(ids))
        self.sources[candidate["source"]] += len(ids)
        self.domains[candidate["domain"]] += len(ids)
        self.metadata.write(canonical({**candidate, "text": text, "index": index, "token_offset": self.offsets[-2],
                                       "num_tokens": len(ids), "question_sha256": qhash,
                                       "solution_sha256": shash, "text_sha256": text_hash(text)}) + "\n")

    def finish(self):
        import numpy as np
        self.tokens.close()
        self.metadata.close()
        if not self.lengths:
            raise ValueError(f"Empty pool: {self.path}")
        np.save(self.path / "offsets.npy", np.asarray(self.offsets, dtype="<i8"), allow_pickle=False)
        np.save(self.path / "lengths.npy", np.asarray(self.lengths, dtype="<i8"), allow_pickle=False)
        boundaries = []
        start, size = 0, 0
        for i, length in enumerate(self.lengths):
            if size + length > CAPACITY:
                boundaries.append((start, i, size))
                start, size = i, 0
            size += length
        boundaries.append((start, len(self.lengths), size))
        packed = np.lib.format.open_memmap(self.path / "input_ids.npy", mode="w+", dtype="<u4", shape=(len(boundaries), CONTEXT))
        labels = np.lib.format.open_memmap(self.path / "labels.npy", mode="w+", dtype="<i8", shape=packed.shape)
        flat = np.memmap(self.path / "tokens.bin", mode="r", dtype="<u4")
        valid_lengths = []
        with (self.path / "packed_metadata.jsonl").open("x") as meta:
            for row, (first, stop, n) in enumerate(boundaries):
                packed[row] = PAD_ID
                labels[row] = -100
                packed[row, :n] = flat[self.offsets[first]:self.offsets[stop]]
                labels[row, :n - 1] = packed[row, 1:n]
                assert int(packed[row, n - 1]) == EOS_ID and n <= CAPACITY
                valid_lengths.append(n)
                meta.write(canonical({"row": row, "first_example": first, "stop_example": stop,
                                      "input_length": n, "standalone_loss_tokens": n - 1,
                                      "valid_input_fraction": n / CONTEXT}) + "\n")
        packed.flush()
        labels.flush()
        np.save(self.path / "input_lengths.npy", np.asarray(valid_lengths, dtype="<i8"), allow_pickle=False)
        np.save(self.path / "valid_lengths.npy", np.asarray(valid_lengths, dtype="<i8") - 1, allow_pickle=False)
        np.save(self.path / "loss_token_counts.npy", np.asarray(valid_lengths, dtype="<i8") - 1, allow_pickle=False)
        del packed, labels, flat
        return {"examples": len(self.lengths), "packed_rows": len(boundaries),
                "valid_input_tokens": self.offsets[-1], "standalone_loss_tokens": self.offsets[-1] - len(boundaries),
                "valid_input_fraction": self.offsets[-1] / (len(boundaries) * CONTEXT),
                "source_tokens": dict(self.sources), "domain_tokens": dict(self.domains),
                "length_quantiles": dict(zip(["min", "p50", "p90", "p95", "p99", "max"],
                                             map(float, np.percentile(self.lengths, [0, 50, 90, 95, 99, 100])))),
                "files": {p.name: {"sha256": digest(p), "bytes": p.stat().st_size} for p in sorted(self.path.iterdir())}}


def inventory(args):
    directory = manifest_dir(args.source_root)
    output = {"manifest_dir": str(directory), "sources": [], "guards": []}
    for name in ("open-r1--OpenR1-Math-220k.json.gz", "nvidia--OpenMathInstruct-2.json.gz", "open-thoughts--OpenThoughts-114k.json.gz"):
        path, manifest = read_manifest(args.source_root, name)
        cached = [Path(args.hf_cache) / ("datasets--" + manifest["repo"].replace("/", "--")) / "snapshots" / manifest["revision"] / f for f in manifest["files"]]
        output["sources"].append({"manifest": str(path), "manifest_sha256": digest(path), **manifest,
                                  "cached_files": [str(p) for p in cached if p.is_file()]})
    for name, repo, revision, split, expected, files in GUARDS:
        cached = [Path(args.hf_cache) / ("datasets--" + repo.replace("/", "--")) / "snapshots" / revision / f for f in files]
        output["guards"].append({"name": name, "repo": repo, "revision": revision, "split": split,
                                 "expected_rows": expected, "files": [{"path": str(p), "available": p.is_file()} for p in cached]})
    return output


def probe(args):
    tokenizer = tokenizer_from_assets(args.tokenizer)
    detector = Decontaminator()
    question = "A protected benchmark asks which object weighs thirteen kilograms after adding the two loads together."
    detector.add(question)
    assert detector.contaminated(question.upper(), "Valid solution") == "exact_normalized"
    assert detector.contaminated("Rewrite: " + question + " Extra context", "Valid solution") == "13gram"
    detector.add("What is the capital of this fictional island?")
    assert detector.contaminated("Repeat the task: What is the capital of this fictional island? Then answer.", "None") == "embedded_exact_normalized"
    bad = {"problem": "Find the integer answer to this arithmetic problem.", "generations": ["<think>We add.</think>\\boxed{5}"],
           "correctness_math_verify": [True], "is_reasoning_complete": [False]}
    assert not openr1_candidates(bad)[0]
    bad["is_reasoning_complete"] = ["true"]
    assert not openr1_candidates(bad)[0]
    bad["is_reasoning_complete"] = [True]
    bad["generations"] = ["<think>We add. \\boxed{5}</think>No final answer"]
    assert not openr1_candidates(bad)[0]
    assert gsm_candidate({"question": "A simple math question.", "answer": "2+3=<<2+3=6>>6\n#### 6"})[1] == "incorrect_calculation"
    assert gsm_candidate({"question": "A simple math question.", "answer": "No final marker"})[1] == "missing_final"
    long = {"question": "Compute a simple integer sum.", "solution": "word " * 5000}
    assert encode_candidate(long, tokenizer)[1] == "overlong_complete_example"
    one = next(generated_candidates(1))
    encoded, reason = encode_candidate(one, tokenizer)
    assert reason is None and encoded[1][-1] == EOS_ID
    assert normalize(one["question"]) == normalize(one["question"].upper())
    assert balanced_boxes(r"Result: \boxed{\frac{1}{2}}") == [r"\frac{1}{2}"]
    gsm_path = cache_file(args.hf_cache, "openai/gsm8k", GSM_REV, "main/train-00000-of-00001.parquet")
    actual_gsm = [gsm_candidate(row) for row in rows(gsm_path, 3)]
    assert all(candidate is not None and reason is None for candidate, reason in actual_gsm)
    generated = list(generated_candidates(100))
    assert len({text_hash(normalize(row["question"])) for row in generated}) == len(generated)
    source_candidates = [item[0] for item in actual_gsm]
    assert all(encode_candidate(row, tokenizer)[1] is None for row in source_candidates)
    import numpy as np
    with tempfile.TemporaryDirectory(prefix="midtrain-probe-") as temporary:
        writer = PoolWriter(Path(temporary) / "pool")
        for candidate in source_candidates + generated[:7]:
            (text, ids), reason = encode_candidate(candidate, tokenizer)
            assert reason is None
            writer.append(candidate, text, ids, text_hash(normalize(candidate["question"])), text_hash(normalize(candidate["solution"])))
        writer.finish()
        inputs = np.load(writer.path / "input_ids.npy", mmap_mode="r")
        targets = np.load(writer.path / "labels.npy", mmap_mode="r")
        lengths = np.load(writer.path / "input_lengths.npy", mmap_mode="r")
        loss_lengths = np.load(writer.path / "valid_lengths.npy", mmap_mode="r")
        for i, n in enumerate(lengths):
            assert n <= CAPACITY and inputs[i, n - 1] == EOS_ID
            assert np.array_equal(targets[i, :n - 1], inputs[i, 1:n])
            assert np.all(targets[i, n - 1:] == -100) and loss_lengths[i] == n - 1
            assert np.all(inputs[i, n:] == PAD_ID)
        del inputs, targets, lengths, loss_lengths
    results = {"status": "passed", "tokenizer_sha256": TOKENIZER_SHA256, "vocab_size": tokenizer.get_vocab_size(),
               "checks": ["strict complete/correct flags", "missing final", "incorrect arithmetic", "overlong drop",
                          "exact normalized contamination", "embedded 13gram contamination", "embedded short prompt", "question dedup normalization", "nested boxed final", "EOS encoding", "three cached GSM8K arithmetic rows", "100 generated unique questions", "mmap complete-example packing and next-token labels"],
               "sample_tokens": len(encoded[1]),
               "generated_sample": {"examples": len(generated), "domain_counts": dict(Counter(row["domain"] for row in generated)),
                                    "token_total": sum(len(encode_candidate(row, tokenizer)[0][1]) for row in generated)}}
    if args.probe_guards:
        _, audits = load_guards(args)
        results["full_guard_audit"] = audits
    return results


def prepare(args):
    tokenizer = tokenizer_from_assets(args.tokenizer)
    detector, guard_audit = load_guards(args)
    output = Path(args.output)
    output.mkdir()  # Existing output means immutable: refuse, never overwrite.
    writers = {split: PoolWriter(output / split) for split in ("train", "holdout")}
    counters = Counter()
    questions, solutions = set(), set()
    source_audit = []
    train_tokens = 0

    def consume(candidates):
        nonlocal train_tokens
        for choices in candidates:
            counters["source_rows"] += 1
            if not choices:
                continue
            selected = None
            for candidate in choices:
                encoded, reason = encode_candidate(candidate, tokenizer)
                if reason:
                    counters[candidate["source"] + ":" + reason] += 1
                    continue
                contamination = detector.contaminated(candidate["question"], candidate["solution"])
                if contamination:
                    counters[candidate["source"] + ":contamination_" + contamination] += 1
                    continue
                if selected is None or len(encoded[1]) < len(selected[1][1]):
                    selected = candidate, encoded
            if selected is None:
                continue
            candidate, (text, ids) = selected
            qhash, shash = text_hash(normalize(candidate["question"])), text_hash(normalize(candidate["solution"]))
            if qhash in questions or shash in solutions:
                counters[candidate["source"] + ":duplicate_question_or_solution"] += 1
                continue
            questions.add(qhash)
            solutions.add(shash)
            # Split membership never depends on read order, model, or source.
            holdout = int(qhash[:16], 16) / 2**64 < args.holdout_fraction
            split = "holdout" if holdout else "train"
            writers[split].append(candidate, text, ids, qhash, shash)
            counters[candidate["source"] + ":accepted_" + split] += 1
            if split == "train":
                train_tokens += len(ids)

    gsm = cache_file(args.hf_cache, "openai/gsm8k", GSM_REV, "main/train-00000-of-00001.parquet", args.download, args.download_dir)
    source_audit.append({"source": "gsm8k_train", "repo": "openai/gsm8k", "revision": GSM_REV,
                         "path": str(gsm), "sha256": digest(gsm), "license": "MIT", "row_limit": args.gsm8k_rows})
    def gsm_rows():
        for row in rows(gsm, args.gsm8k_rows):
            candidate, reason = gsm_candidate(row)
            if reason:
                counters["gsm8k_train:" + reason] += 1
            yield [candidate] if candidate else []
    consume(gsm_rows())
    if args.openr1_files:
        manifest_path, manifest = read_manifest(args.source_root, "open-r1--OpenR1-Math-220k.json.gz")
        if args.openr1_files > len(manifest["files"]):
            raise ValueError("Requested more OpenR1 files than pinned manifest contains")
        remaining = args.openr1_rows
        for filename in manifest["files"][:args.openr1_files]:
            if remaining <= 0:
                break
            path = cache_file(args.hf_cache, manifest["repo"], manifest["revision"], filename, args.download, args.download_dir)
            source_audit.append({"source": "openr1", "repo": manifest["repo"], "revision": manifest["revision"],
                                 "manifest_sha256": digest(manifest_path), "path": str(path), "sha256": digest(path),
                                 "license": "Apache-2.0", "row_limit": remaining})
            seen = 0
            def open_rows():
                nonlocal seen
                for row in rows(path, remaining):
                    seen += 1
                    candidates, reason = openr1_candidates(row)
                    if reason:
                        counters["openr1:" + reason] += 1
                    yield candidates
            consume(open_rows())
            remaining -= seen
    consume(([candidate] for candidate in generated_candidates(args.generated_count)))
    stats = {split: writer.finish() for split, writer in writers.items()}
    if train_tokens < args.min_train_tokens:
        raise ValueError(f"Train corpus has {train_tokens} tokens, below required {args.min_train_tokens}; no usable manifest published")
    instruction_fraction = stats["train"]["domain_tokens"].get("instruction", 0) / train_tokens
    if instruction_fraction > args.max_instruction_fraction:
        raise ValueError(f"Instruction fraction {instruction_fraction:.4f} exceeds {args.max_instruction_fraction}; no manifest published")
    manifest = {"format": "midtrain_complete_examples_v1", "sequence_length": CONTEXT, "packed_capacity": CAPACITY,
                "eos_id": EOS_ID, "pad_id": PAD_ID, "input_lengths_semantics": "input prefix INCLUDING final EOS, <=4095",
                "valid_lengths_semantics": "standalone loss-bearing prefix length (input_lengths - 1)",
                "labels_semantics": "next input token within prefix; final prefix and padding -100; overlay caller assigns final EOS->base-tail target",
                "loss_token_counts_semantics": "standalone unmasked labels, same as valid_lengths",
                "tokenizer": {"path": str(args.tokenizer), "sha256": TOKENIZER_SHA256, "config_sha256": TOKENIZER_CONFIG_SHA256},
                "script_sha256": digest(__file__), "guards": guard_audit, "sources": source_audit,
                "generated": {"count_requested": args.generated_count, "deterministic": True},
                "holdout": {"fraction": args.holdout_fraction, "rule": "sha256(normalized question) first64bits/2**64 < fraction; no train use"},
                "serialization": "Question: {question}\\nAnswer: {full_solution}\\n + existing EOS token",
                "decontamination": "NFKC casefold alphanumeric normalization exact SHA256 including embedded short prompts + any contiguous 13 normalized words over question, solution, concatenation; fail closed full guards",
                "counters": dict(counters), "pools": stats, "instruction_train_input_token_fraction": instruction_fraction}
    manifest["corpus_sha256"] = text_hash(canonical(manifest))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for split in writers:
        for path in (output / split).iterdir():
            path.chmod(0o444)
        (output / split).chmod(0o555)
    (output / "manifest.json").chmod(0o444)
    output.chmod(0o555)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "probe", "prepare"))
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--hf-cache", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--download-dir", type=Path)
    parser.add_argument("--probe-guards", action="store_true")
    parser.add_argument("--gsm8k-rows", type=int, default=7473)
    parser.add_argument("--openr1-files", type=int, default=0)
    parser.add_argument("--openr1-rows", type=int, default=100000)
    parser.add_argument("--generated-count", type=int, default=10000)
    parser.add_argument("--holdout-fraction", type=float, default=0.05)
    parser.add_argument("--min-train-tokens", type=int, default=0)
    parser.add_argument("--max-instruction-fraction", type=float, default=0.15)
    args = parser.parse_args()
    if args.command == "prepare" and args.output is None:
        parser.error("prepare requires --output")
    if not 0 < args.holdout_fraction < 1 or not 0 < args.max_instruction_fraction < 1:
        parser.error("Invalid holdout or instruction fraction")
    if min(args.gsm8k_rows, args.openr1_files, args.openr1_rows, args.generated_count, args.min_train_tokens) < 0:
        parser.error("Counts must be nonnegative")
    if args.download and args.download_dir is None:
        parser.error("--download requires explicit --download-dir")
    result = {"inventory": inventory, "probe": probe, "prepare": prepare}[args.command](args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
