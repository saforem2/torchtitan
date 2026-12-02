# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run an auditable AGPT behavior tier through lm-eval's HF backend."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import re
from pathlib import Path


# task, capability, dataset, harness evaluation split, shots, primary metrics
TASKS = {
    "gsm8k": (
        "generated arithmetic reasoning",
        "openai/gsm8k",
        "test",
        5,
        ("exact_match,strict-match", "exact_match,flexible-extract"),
    ),
    "drop": (
        "passage-grounded numerical QA",
        "EleutherAI/drop",
        "validation",
        0,
        ("em,none", "f1,none"),
    ),
    "hellaswag": (
        "commonsense continuation regression",
        "Rowan/hellaswag",
        "validation",
        0,
        ("acc,none", "acc_norm,none"),
    ),
    "arc_easy": (
        "science answer-content regression",
        "allenai/ai2_arc",
        "test",
        0,
        ("acc,none", "acc_norm,none"),
    ),
    "ifeval": (
        "verifiable instruction compliance",
        "google/IFEval",
        "train",
        0,
        ("prompt_level_strict_acc,none", "inst_level_strict_acc,none"),
    ),
}
GEN_LIMITS = {"gsm8k": 256, "drop": 64, "ifeval": 1280}
DEFAULT_TASKS = tuple(TASKS)
HARNESS_VERSION = "0.4.12"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, result):
    from lm_eval.utils import handle_non_serializable

    path.write_text(
        json.dumps(result, indent=2, default=handle_non_serializable) + "\n"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--adapter", type=Path, help="AGPT campaign adapter.pt")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=DEFAULT_TASKS)
    parser.add_argument(
        "--limit",
        type=int,
        default=64,
        help="Prefix limit per task, 0 evaluates full splits",
    )
    parser.add_argument(
        "--panel", type=Path, help="Explicit shared indices for paired comparisons"
    )
    parser.add_argument("--device", default="xpu:0")
    parser.add_argument(
        "--chat-template",
        action="store_true",
        help="Apply the checkpoint's native template",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate harness and load pinned datasets without inference",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not contact the Hub while resolving datasets",
    )
    args = parser.parse_args()
    if args.limit < 0 or len(set(args.tasks)) != len(args.tasks):
        parser.error("require a nonnegative limit and unique tasks")
    return args


def load_tasks(names, revisions, offline):
    from lm_eval.tasks import TaskManager

    manager = TaskManager()
    tasks = {}
    provenance = {}
    for name in names:
        behavior, dataset, split, shots, _ = TASKS[name]
        entry = manager.task_index[name]
        definition = Path(entry.yaml_path)
        revision = revisions[dataset]
        if not re.fullmatch("[0-9a-f]{40}", revision):
            raise RuntimeError(f"Unexpected dataset revision for {name}")
        kwargs = {"revision": revision}
        if offline:
            from datasets import DownloadConfig

            kwargs["download_config"] = DownloadConfig(local_files_only=True)
        selected = manager.load(
            {
                "group": f"behavior_{name}",
                "task": [{"task": name, "dataset_kwargs": kwargs}],
            }
        )
        task = selected["tasks"][name]
        config = task.config
        actual_split = config.test_split or config.validation_split
        if (config.dataset_path, actual_split) != (dataset, split):
            raise RuntimeError(f"Unexpected task definition: {definition}")
        tasks[name] = task
        provenance[name] = dict(
            behavior=behavior,
            dataset=dataset,
            revision=revision,
            split=split,
            shots=shots,
            yaml_sha256=digest(definition),
        )
    return manager, tasks, provenance


def attach_agpt_adapter(model, adapter_path):
    import torch
    from torch.nn.functional import linear

    state = torch.load(adapter_path, map_location="cpu", weights_only=True)
    projections = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    layers = model.model.layers
    expected = {f"{i}.{projection}" for i in range(12) for projection in projections}
    if len(layers) != 12 or state.keys() != expected:
        raise ValueError("Expected the complete 12-layer AGPT rank-16 adapter")

    def hook(a, b):
        def residual(_module, inputs, output):
            x = inputs[0]
            return output + 2 * linear(linear(x, a.to(x.dtype)), b.to(x.dtype))

        return residual

    for i, layer in enumerate(layers):
        for projection in projections:
            group = layer.self_attn if projection in projections[:4] else layer.mlp
            module = getattr(group, projection)
            a, b = (state[f"{i}.{projection}"][k] for k in ("a", "b"))
            if a.shape != (16, module.in_features) or b.shape != (
                module.out_features,
                16,
            ):
                raise ValueError(f"Unexpected adapter shape at {i}.{projection}")
            module.register_forward_hook(
                hook(a.to(module.weight.device), b.to(module.weight.device))
            )


def run(args):
    import os

    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    version = importlib.metadata.version("lm-eval")
    if version != HARNESS_VERSION:
        raise RuntimeError(f"Requires lm-eval {HARNESS_VERSION}, found {version}")
    revisions = json.loads(
        Path(__file__).with_name("dataset-revisions.json").read_text()
    )
    manager, tasks, provenance = load_tasks(args.tasks, revisions, args.offline)
    panel = json.loads(args.panel.read_text()) if args.panel else None
    if panel:
        for name, task in tasks.items():
            indices = panel["samples"][name]
            split_size = len(task.eval_docs)
            if (
                panel["expected_split_sizes"][name] != split_size
                or not indices
                or len(indices) != len(set(indices))
                or any(i < 0 or i >= split_size for i in indices)
                or set(indices).intersection(panel["exclude"].get(name, ()))
            ):
                raise ValueError(f"Invalid comparison panel for {name}")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        harness=version,
        model=str(args.checkpoint.resolve()),
        dataset_and_protocol=provenance,
        prompt_limit=None if panel else args.limit or None,
        generation_caps={k: GEN_LIMITS[k] for k in args.tasks if k in GEN_LIMITS},
        chat_template=args.chat_template,
        device=args.device,
        dtype="bfloat16",
        softmax_dtype="float32",
        batch_size=1,
        max_length=4096,
        seed=491,
    )
    if panel:
        manifest["panel_sha256"] = digest(args.panel)
        manifest["panel"] = panel
    if args.adapter:
        manifest["adapter_sha256"] = digest(args.adapter)
    from transformers import AutoConfig, AutoTokenizer

    native_config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    for which in ("eos", "bos"):
        attr = which + "_token_id"
        expected = getattr(native_config, attr)
        if getattr(tokenizer, attr) is None and expected is not None:
            if tokenizer.convert_ids_to_tokens(expected) is None:
                raise RuntimeError(
                    f"Checkpoint {attr} is absent from tokenizer vocabulary"
                )
            setattr(tokenizer, attr, expected)
        actual = getattr(tokenizer, attr)
        if expected is not None and actual != expected:
            raise RuntimeError(
                f"Mismatched {attr}: checkpoint={expected}, tokenizer={actual}"
            )
        if which == "eos" and actual is None:
            raise RuntimeError("Generation requires a known EOS")
        manifest[attr] = actual
    write(args.output / "manifest.json", manifest)
    if args.preflight:
        print(f"PREFLIGHT_OK: {', '.join(tasks)}", flush=True)
        return

    import torch
    import transformers.modeling_utils as modeling_utils
    from lm_eval.evaluator import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    # Same XPU weight-loading workaround as eval-20b-v2.sh.
    modeling_utils.caching_allocator_warmup = lambda *a, **kw: None
    if args.device.startswith("xpu") and torch.xpu.device_count() != 1:
        raise RuntimeError("Expected exactly one visible XPU tile")
    model = HFLM(
        pretrained=str(args.checkpoint),
        tokenizer=tokenizer,
        device=args.device,
        batch_size=1,
        max_length=4096,
        dtype="bfloat16",
        softmax_dtype="float32",
    )
    if args.adapter:
        attach_agpt_adapter(model.model, args.adapter)
    summary = {}
    for name, task in tasks.items():
        shots = TASKS[name][3]
        limit = None if panel else args.limit or None
        indices = panel["samples"][name] if panel else None
        expected_n = len(indices) if indices else limit or len(task.eval_docs)
        options = None
        if name in GEN_LIMITS:
            options = {"max_gen_toks": GEN_LIMITS[name], "do_sample": False}
        print(f"RUN {name} shots={shots} limit={limit}", flush=True)
        result = simple_evaluate(
            model=model,
            tasks=[task],
            num_fewshot=shots,
            limit=limit,
            samples={name: indices} if indices else None,
            batch_size=1,
            task_manager=manager,
            apply_chat_template=args.chat_template,
            gen_kwargs=options,
            bootstrap_iters=2000,
            log_samples=True,
            random_seed=491,
            torch_random_seed=491,
            numpy_random_seed=491,
            fewshot_random_seed=491,
        )
        n = result["n-samples"][name]["effective"]
        samples = result.pop("samples")[name]
        metrics = result["results"][name]
        required = TASKS[name][4]
        observed = {(r["doc_id"], r["filter"]) for r in samples}
        expected_ids = indices if indices is not None else range(expected_n)
        expected = {
            (i, field.split(",", 1)[1]) for i in expected_ids for field in required
        }
        if (
            n != expected_n
            or len(observed) != len(samples)
            or observed != expected
            or not all(
                key in metrics and math.isfinite(metrics[key]) for key in required
            )
            or result["n-shot"][name] != shots
        ):
            raise RuntimeError(f"{name} produced an incomplete result ({n=})")
        write(args.output / f"{name}-samples.json", samples)
        write(args.output / f"{name}-results.json", result)
        summary[name] = dict(n=n, metrics={key: metrics[key] for key in required})
    write(args.output / "results.json", summary)


if __name__ == "__main__":
    run(parse_args())
