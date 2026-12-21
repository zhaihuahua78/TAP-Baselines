"""ZERO with the seven-template ensemble. See LICENSE and ../SOURCES.md."""
import torch

TEMPLATES = ['a bad photo of the {}.', 'a {} in a video game.', 'a origami {}.',
             'a photo of the small {}.', 'art of the {}.', 'a photo of the large {}.',
             'itap of a {}.']


def vote(similarities, scale):
    # Retain 30% lowest-entropy views; vote at effectively zero temperature.
    logp = (similarities.float() * scale).log_softmax(1)
    order = (-(logp.exp()*logp).sum(1)).argsort()
    count = max(1, int(len(order)*0.3))
    filtered = similarities[order[:count]]
    votes = (filtered.float()/torch.finfo(filtered.dtype).eps).softmax(1).sum(0)
    tied = votes == votes.max()
    if tied.sum() == 1:
        return votes.argmax()
    # Break ties by scanning the remaining views in confidence order.
    remaining = similarities[order[count:]]
    preds = remaining.argmax(1)
    candidates = preds[tied[preds]]
    if len(candidates):
        return candidates[0]
    fallback = remaining[0] if len(remaining) else filtered[0]
    return fallback.masked_fill(~tied, -torch.inf).argmax()
