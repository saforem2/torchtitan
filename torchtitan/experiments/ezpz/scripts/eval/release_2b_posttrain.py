# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Build and smoke-test an AGPT-2B post-trained release directory.

``build`` creates a NEW directory next to nothing it modifies: weights and
unchanged metadata are hardlinked from the source model dir (no new blocks on a
quota-bound filesystem), ``tokenizer_config.json`` is rewritten with the AGPT
chat template bundled under ``chat_template``, and ``generation_config.json``
is written with the AGPT terminators ``eos_token_id=[1, 107]`` (``<eos>``,
``<end_of_turn>``) and greedy defaults.  ``SHA256SUMS`` covers the files
present at build time; regenerate it (``sha256sum``) after adding
``MODEL_CARD.md`` and ``SMOKE.json``.

``smoke`` loads a release dir with ``transformers``, checks that the bundled
template renders the AGPT training serialization (no BOS,
``<start_of_turn>user`` / ``<start_of_turn>model``), and greedily generates
three prompts, failing unless every generation stops on ``<end_of_turn>``.

    python release_2b_posttrain.py build --src <hf-dir> --dst <new-dir> \
        --link model.safetensors=model-00001-of-00001.safetensors
    python release_2b_posttrain.py smoke --model <new-dir> --out <file.json>
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

# The AGPT SFT serialization (lineage B Grain SFT and lineage A TRL SFT):
# system/user -> user turn, assistant -> model turn, no BOS.
AGPT_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' or message['role'] == 'user' %}"
    "<start_of_turn>user\n{{ message['content'].lstrip('\\n') }}<end_of_turn>\n"
    "{% elif message['role'] == 'assistant' %}"
    "<start_of_turn>model\n{% generation %}"
    "{{ message['content'].lstrip('\\n') }}<end_of_turn>\n"
    "{% endgeneration %}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)
END_OF_TURN_ID = 107
EOS_ID = 1
HARDLINKED = (
    "config.json",
    "tokenizer.json",
    "tokenizer.model",
    "special_tokens_map.json",
)
SMOKE_PROMPTS = (
    "What is the capital of France?",
    (
        "Natalia sold clips to 48 of her friends in April, and then she sold half "
        "as many clips in May. How many clips did Natalia sell altogether in "
        "April and May?"
    ),
    "Write a haiku about the ocean.",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def build(args: argparse.Namespace) -> None:
    src, dst = Path(args.src).resolve(), Path(args.dst)
    if dst.exists():
        raise SystemExit(f"refusing existing destination {dst}")
    links = {name: name for name in HARDLINKED}
    for spec in args.link:
        out_name, _, in_name = spec.partition("=")
        links[out_name] = in_name or out_name
    links.setdefault("model.safetensors", "model.safetensors")
    missing = [n for n in links.values() if not (src / n).is_file()]
    if missing:
        raise SystemExit(f"missing in {src}: {missing}")
    dst.mkdir(parents=True)
    for out_name, in_name in sorted(links.items()):
        os.link(src / in_name, dst / out_name)

    tok_cfg = json.loads((src / "tokenizer_config.json").read_text())
    existing = tok_cfg.get("chat_template")
    if existing not in (None, AGPT_CHAT_TEMPLATE):
        raise SystemExit("source tokenizer_config.json has a different chat_template")
    tok_cfg["chat_template"] = AGPT_CHAT_TEMPLATE
    (dst / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n")

    model_cfg = json.loads((src / "config.json").read_text())
    gen_cfg = {
        "bos_token_id": model_cfg.get("bos_token_id", 2),
        "eos_token_id": [EOS_ID, END_OF_TURN_ID],
        "pad_token_id": 0,
        "do_sample": False,
    }
    (dst / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2) + "\n")

    files = sorted(p.name for p in dst.iterdir() if p.is_file())
    lines = [f"{_sha256(dst / n)}  {n}" for n in files]
    (dst / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def smoke(args: argparse.Namespace) -> None:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.chat_template != AGPT_CHAT_TEMPLATE:
        raise SystemExit("tokenizer chat_template is not the AGPT template")
    msgs = [{"role": "user", "content": "hi"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if text != "<start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n":
        raise SystemExit(f"unexpected rendering {text!r}")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    if list(model.generation_config.eos_token_id) != [EOS_ID, END_OF_TURN_ID]:
        raise SystemExit(f"eos_token_id={model.generation_config.eos_token_id}")
    results = []
    for prompt in SMOKE_PROMPTS:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        input_ids = ids["input_ids"]
        if input_ids[0, 0].item() == tok.bos_token_id:
            raise SystemExit("apply_chat_template added a BOS token")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=args.max_new_tokens)
        new = out[0, input_ids.shape[1] :].tolist()
        stopped = bool(new) and new[-1] == END_OF_TURN_ID
        answer = tok.decode(new, skip_special_tokens=True).strip()
        results.append(
            {
                "prompt": prompt,
                "answer": answer,
                "new_tokens": len(new),
                "stopped_on_end_of_turn": stopped,
            }
        )
        print(json.dumps(results[-1]), flush=True)
    record = {
        "model": str(Path(args.model).resolve()),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "dtype": "float32",
        "decoding": f"greedy, max_new_tokens={args.max_new_tokens}",
        "results": results,
    }
    Path(args.out).write_text(json.dumps(record, indent=2) + "\n")
    if not all(r["stopped_on_end_of_turn"] for r in results):
        raise SystemExit("a generation did not stop on <end_of_turn>")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--src", required=True)
    b.add_argument("--dst", required=True)
    b.add_argument(
        "--link",
        action="append",
        default=[],
        help="extra hardlink OUT=IN (IN defaults to OUT), e.g. EVALUATION.json",
    )
    s = sub.add_parser("smoke")
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()
    build(args) if args.cmd == "build" else smoke(args)


if __name__ == "__main__":
    sys.exit(main())
