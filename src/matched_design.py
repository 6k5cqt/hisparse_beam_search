"""Matched forks conditional on generating one of five initial tokens."""


def advance(active, logits, eos):
    scores, choices = logits.log_softmax(-1).topk(8, dim=-1)
    next_active = []
    for parent, ((score, path, _, _), row_scores, row_tokens) in enumerate(
        zip(active, scores.tolist(), choices.tolist())
    ):
        if len(path) == 1:
            count = 4 if parent == 0 else 1
            candidates = [(prob, token) for prob, token in zip(row_scores, row_tokens) if token not in eos]
            candidates = candidates[:count]
        else:
            candidates = [] if row_tokens[0] in eos else [(row_scores[0], row_tokens[0])]
        next_active.extend((score + prob, (*path, token), parent, token) for prob, token in candidates)
    return next_active


def groups(records, count):
    primary = records[0]["path"][0]
    by_depth = {}
    for index, row in enumerate(records):
        if row["depth"] < 2:
            continue
        siblings, controls = by_depth.setdefault(row["depth"], ([], []))
        role = siblings if row["path"][0] == primary else controls
        role.append(index)
    for depth, (siblings, controls) in sorted(by_depth.items()):
        yield depth - 1, depth, siblings if len(siblings) == count else None, controls if len(controls) == count else None
