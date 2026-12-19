# Small release hardening

**Keep Nano live.** Small `28bd04fdf5104229` passed local infrastructure and state checks. Both it and the previous Small candidate completed only 8 of 12 new dialogues. No cloud resources were created or modified. The [previous private run](SMALL_STAGING.md) used older weights.

## New dialogue evaluation

The [new prompts](../training/release_cases.py) cover the 12 original topics. Normalized wording is tested against earlier readiness prompts and the training generators. These are authored synthetic cases scored against exact replies. They are independent of fitting but have no external human grading.

Both candidates received [the same scores](results/hardening-dialogue.json). All 12 openings matched, 10 of 12 follow-ups matched and 9 of 12 redirects matched. All 12 arithmetic controls passed. The router rejected 11 of 12 unrelated requests. A railway complaint triggered an answer about rating the assistant. Two requests for examples failed, as did redirects about conversational recall, transformer attention and learning from mistakes. Keep these results as a baseline and reserve different wording for the next release review.

## Concurrency and memory

The loader now serializes concurrent cache misses and reads checkpoint hashes in chunks. A four-way cold-load test verified one checkpoint read and one shared model instance. All 108 backend tests passed, with one existing Mangum event-loop deprecation warning.

The [three-minute loopback run](results/hardening-soak.json) used four separate owners and one Torch thread. Each round replayed 12 long conversations plus four mixed sessions with topic selection, programming questions, integer traces and percentage follow-ups. All 4,968 replies matched the corresponding 184 single-client references. The harness checked the version and step on every turn and verified session cleanup each round. All 54 attempts to read or delete another owner's session returned 404. Racing two writes at one step yielded HTTP 200 and 409.

Throughput was 27.06 chats/s over 183.61 seconds. Server RSS rose from 247.2 MiB after warmup to 255.0 MiB at the end, peaking at a sampled 257.4 MiB. These are short local observations with an uncontrolled host load. They cannot establish long-term memory stability or managed-service latency.

The longer run began before the checkpoint switch fix. A [final-code repeat](results/hardening-final.json) checked another 2,760 replies over 62.54 seconds. All matched, all 30 cross-owner attempts failed as expected, and peak sampled RSS was 255.9 MiB. The difference in throughput between runs is not a controlled speed comparison.

## Package and rollback

The local Linux AMD64 [container probe](results/hardening-image.json) ran without network access, with a read-only filesystem, writable temporary storage and a 1,024 MiB memory limit. Startup through readiness took 4.12 seconds. Peak resident memory was 279.4 MiB. The 63-turn retention probe and five additional checks for arithmetic continuation, branching and paired lessons passed. Both SAM templates passed local lint for Sydney.

The [local rollback exercise](results/hardening-rollback.json) loaded Nano, then Small, then Nano again using the same temporary SQLite session and updated serving code. It retained all six replies, reset the checkpoint-specific activations on both changes and rejected both attempts to regenerate an old version's answer. It did not exercise a managed alias, the existing deployed Nano image or DynamoDB.

The next production decision needs stronger performance on unfamiliar wording and a separate managed validation of the selected image and rollback path. Any new staging resources require separate cost approval.

## Reproduce locally

~~~powershell
$env:CITTA_MODEL="runs/scale/small"
$env:CITTA_THREADS="1"
python -m pytest backend -q
python -m training.readiness runs/reason-v2/small runs/scale/small --release --out runs/release.json
python -m training.http_load runs/scale/small --soak-seconds 180 --out runs/soak.json
python -m training.rollback_eval runs/active runs/scale/small --out runs/switch.json
python -m infrastructure.check_image runs/scale/small
sam validate --lint --region ap-southeast-2 --template-file infrastructure/staging.yaml
sam validate --lint --region ap-southeast-2 --template-file infrastructure/template.yaml
~~~
