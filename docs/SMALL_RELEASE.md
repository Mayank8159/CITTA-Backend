# Small release 793a39d4685a1a12

The primary classifier now has 1,180 training examples. Eight new examples address chat retention and eight cover interruptions at work. The decoder, programming classifier and tokenizer are unchanged. The [previous comparison](MATURITY.md) records earlier checkpoints. The current training command builds v8.

## Local verification

- Both repaired conversations matched all three expected responses. The [12-dialogue suite](results/small-release-check.json) scored 36/36 replies, 12/12 arithmetic controls and 12/12 unrelated requests. These are regression tests because the failures informed training.
- Four [fresh questions](results/small-release-fresh.json) matched their intended topics. This is a small synthetic sample.
- The [earlier suites](results/small-release-reg.json) passed 72/72 three-turn dialogues. Two older programming checks still scored 7/8 and 5/8 against generic reference replies.
- All [24 six-turn conversations](results/small-release-six.json) and [eight context checks](results/small-release-context.json) passed.
- All 112 backend tests passed. The Linux AMD64 container reached readiness in 5.88 seconds locally and used 287,432 KiB peak resident memory under a 1 GiB limit. It passed the 63-turn probe and five additional checks.

The Small release bundle is in runs/promote/small. After the [Medium deployment](MEDIUM.md), Small is preserved in runs/small-rollback-793a39d4685a1a12 and Lambda version 2. Nano is preserved in runs/nano-rollback-8476fd2108e61616. Use the release bundle with infrastructure.check_image when building Small.

## Sydney deployment on 19 December 2026

The private Lambda passed both repaired conversations and anonymous rejection before promotion. The production stack updated the live alias to version 2 and retained Nano version 1. The image digest is sha256:4662d29fd869d6cd4a1c5f9f5d1c27c25d7631f8cdc91ffdbb206c6092801e69.

The [existing gateway](https://rkhz7cngr0.execute-api.ap-southeast-2.amazonaws.com/ready) returned the expected model version. Health, anonymous rejection, authenticated chat, arithmetic, regeneration, feedback and synthetic session deletion passed. The verified endpoint and timestamp are in runs/deployment.json.
