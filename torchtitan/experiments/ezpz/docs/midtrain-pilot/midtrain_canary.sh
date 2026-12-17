#!/bin/bash --login
set -eo pipefail
ROOT=/home/foremans/midtrain-4b-20261206
python "$ROOT/artifacts/midtrain_probe.py"
[[ -f "$ROOT/artifacts/corpus-validation.json" ]] || { echo 'FATAL: corpus validation absent'; exit 1; }
python - "$ROOT/artifacts/corpus-validation.json" <<'PY'
import json,sys
result=json.load(open(sys.argv[1]))
assert result['status']=='passed' and result['corpus']['full_guards_rechecked']==8
assert result['corpus']['pools']['train']['actual_input_tokens']>=20000000
print('MIDTRAIN_CORPUS_ACCEPTED')
PY
bash "$ROOT/artifacts/midtrain_train.sh" canary
python "$ROOT/artifacts/midtrain_validate.py" --root "$ROOT" --run canary --last-step 56104 --world-size 96 --read-optimizer-steps
