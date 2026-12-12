#!/bin/bash --login
set -eo pipefail
ROOT=/home/foremans/midtrain-4b-20261206
python - "$ROOT/artifacts/canary-validation.json" "$ROOT/artifacts/corpus-validation.json" <<'PY'
import json,sys
canary=json.load(open(sys.argv[1]));corpus=json.load(open(sys.argv[2]))
assert canary['status']=='passed' and corpus['status']=='passed'
assert canary['selected_interval']==[56101,56104]
assert canary['matched_global_tokens_per_update']==25165824
assert set(canary['arms'])=={'control','treatment'}
assert all(arm['checkpoint']['custom_loader_ranks']==96 and arm['checkpoint']['stored_optimizer_steps_read']==243 for arm in canary['arms'].values())
assert sum(row['reasoning_input_tokens'] for row in canary['arms']['treatment']['per_step_exposure']) > 0
assert corpus['corpus']['full_guards_rechecked']==8
print('MIDTRAIN_CANARY_ACCEPTED fullstate finiteupdates matchedbudget nativecheckpoint')
PY
bash "$ROOT/artifacts/midtrain_train.sh" pilot
python "$ROOT/artifacts/midtrain_validate.py" --root "$ROOT" --run pilot --last-step 56140 --world-size 96 --read-optimizer-steps
