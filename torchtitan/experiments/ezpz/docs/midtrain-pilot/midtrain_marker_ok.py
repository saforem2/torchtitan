#!/usr/bin/env python3
import json, hashlib, sys, os

marker_path, dcp, expected_metadata_sha, stage = sys.argv[1:5]
expected_metadata_sha = None if expected_metadata_sha in ('', '-') else expected_metadata_sha

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

try:
    marker = json.load(open(marker_path))
except Exception as error:
    sys.stderr.write('marker unreadable: %s\n' % error)
    sys.exit(1)
if marker.get('status') != 'complete' or marker.get('stage') != stage:
    sys.stderr.write('marker status/stage mismatch\n')
    sys.exit(1)
provenance = marker.get('provenance') or {}
if provenance.get('stage') not in (None, stage):
    sys.stderr.write('marker provenance stage mismatch\n')
    sys.exit(1)
recorded_dcp = provenance.get('dcp')
if not recorded_dcp or os.path.realpath(recorded_dcp) != os.path.realpath(dcp):
    sys.stderr.write('marker DCP mismatch: %s\n' % recorded_dcp)
    sys.exit(1)
try:
    actual = sha(os.path.join(dcp, '.metadata'))
except OSError as error:
    sys.stderr.write('cannot hash DCP metadata: %s\n' % error)
    sys.exit(1)
if expected_metadata_sha and provenance.get('metadata_sha256') != expected_metadata_sha:
    sys.stderr.write('marker metadata_sha256 mismatch with contract\n')
    sys.exit(1)
if provenance.get('metadata_sha256') != actual:
    sys.stderr.write('marker metadata_sha256 does not match checkpoint on disk\n')
    sys.exit(1)
print('marker OK')
