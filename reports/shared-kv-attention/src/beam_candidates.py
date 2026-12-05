"""Expand beam paths using candidate token log probabilities."""


def expand_beams(paths, scores, logits, width, eos, finished):
    log_probs, tokens = logits.log_softmax(-1).topk(width * 2, dim=-1)
    candidates = []
    for parent, (row_tokens, row_probs) in enumerate(zip(tokens.tolist(), log_probs.tolist())):
        candidates.extend(
            (scores[parent] + prob, parent, token) for token, prob in zip(row_tokens, row_probs)
        )
    candidates.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))
    active = []
    for rank, (score, parent, token) in enumerate(candidates):
        path = (*paths[parent], token)
        if token in eos:
            if rank < width:
                finished.append((score, path))
        else:
            active.append((score, path, parent, token))
            if len(active) == width:
                break
    return active


