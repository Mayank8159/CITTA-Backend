"""Training and serving share the same explicit subject and follow-up cues."""


def example_prompt(anchor, index):
    return ("example", "another", "more")[index] + " " + anchor


def followup_prompt(router, topics, records):
    count = 0
    for record in records:
        if not record.get("session_id") or record.get("kind") != "episodic":
            continue
        topic = record.get("intent")
        if topic == "followup":
            count += 1
            continue
        if topic in topics:
            return example_prompt(router["anchors"][topic], count % 3)
        break
    return None
