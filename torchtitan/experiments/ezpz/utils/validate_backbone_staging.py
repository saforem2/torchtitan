# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Refuse to let a staged backbone replace the live one if it is gutted.

Usage: validate_backbone_staging.py <staging.json> <live.json>
Exit 0 = staging may replace live; non-zero = keep live cache.
"""
import json
import sys


def loss_points(payload):
    total = 0
    chains = payload.get("chains") if isinstance(payload, dict) else None
    if not isinstance(chains, dict):
        return 0
    for chain in chains.values():
        series = chain.get("series") if isinstance(chain, dict) else None
        loss = series.get("loss") if isinstance(series, dict) else None
        if isinstance(loss, list):
            total += len(loss)
    return total


def main():
    staging, live = sys.argv[1], sys.argv[2]
    try:
        staged = json.load(open(staging))
    except Exception as exc:
        print("staging unreadable: %s" % exc)
        return 2
    staged_pts = loss_points(staged)
    live_pts = 0
    try:
        live_pts = loss_points(json.load(open(live)))
    except Exception:
        pass
    print("staged loss_points=%d live loss_points=%d" % (staged_pts, live_pts))
    if staged_pts < 200:
        print("reject: staged payload nearly empty")
        return 3
    if live_pts >= 200 and staged_pts < 0.6 * live_pts:
        print("reject: staged payload lost >40% of live loss history")
        return 4
    if not isinstance(staged.get("chains"), dict) or not staged["chains"]:
        print("reject: no chains")
        return 5
    print("accept")
    return 0


if __name__ == "__main__":
    sys.exit(main())
