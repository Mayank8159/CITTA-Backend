# Small release 793a39d4685a1a12

The primary classifier now has 1,180 training examples. Eight new examples address chat retention and eight cover interruptions at work. The decoder, programming classifier and tokenizer are unchanged. The [previous comparison](MATURITY.md) records earlier checkpoints. The current training command builds v8.

## Local verification

- Both repaired conversations matched all three expected responses. The [12-dialogue suite](results/small-release-check.json) scored 36/36 replies, 12/12 arithmetic controls and 12/12 unrelated requests. These are regression tests because the failures informed training.
- Four [fresh questions](results/small-release-fresh.json) matched their intended topics. This is a small synthetic sample.
- The [earlier suites](results/small-release-reg.json) passed 72/72 three-turn dialogues. Two older programming checks still scored 7/8 and 5/8 against generic reference replies.
- All [24 six-turn conversations](results/small-release-six.json) and [eight context checks](results/small-release-context.json) passed.
- All 112 backend tests passed. The Linux AMD64 container reached readiness in 5.88 seconds locally and used 287,432 KiB peak resident memory under a 1 GiB limit. It passed the 63-turn probe and five additional checks.

The release bundle is in runs/promote/small. The historical runs/active directory contains Nano. Use the release bundle with infrastructure.check_image when building Small.
