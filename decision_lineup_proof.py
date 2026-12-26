from collections import Counter
from draft_plate_geometry import locate
from replay_vision import cjk



def supporting_read(frame, side, nameplates, known):
    """One-mismatched-glyph cross-check for a final pick, never a standalone identity label."""
    hits = set()
    for plate in locate(frame).get(side, ()):
        reads = nameplates.rec(plate.crops(frame))[0]
        words = Counter(cjk(raw) for raw, score in reads if score >= .9 and len(cjk(raw)) >= 2)
        if len(words) != 1:
            continue
        word, votes = next(iter(words.items()))
        if votes <= len(reads) / 2:
            continue
        if word in known:
            hits.add((known[word], word))
            continue
        candidates = [name for text, name in known.items() if len(text) == len(word)
                      and sum(a != b for a, b in zip(text, word)) == 1]
        if len(candidates) == 1:
            hits.add((candidates[0], word))
    return next(iter(hits)) if len(hits) == 1 else None
