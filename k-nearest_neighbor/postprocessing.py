"""
Usage (pseudocode, one video):
 
    knn = KNN.load("model.csv")
    latents = [encoder(window) for window in sliding_windows(video)]
 
    window_results = []
    for z in latents:                                      # temporal order
        candidates = knn.predict_candidates(z, n=3)        # [(label, dist), ...]
        candidates = filter_by_threshold(candidates, max_dist=0.3)
        window_results.append(candidates)                  # [] = no word
 
    sequence = collapse_sequence(window_results)           # one entry per sign
    prompt_text = format_for_llm(sequence)                 # "WETTER | MORGEN (alt: ...)"
    sentence = llm(prompt_text)
"""

DEFAULT_MAX_DIST = 0.3 
 
def filter_by_threshold(candidates, max_dist=DEFAULT_MAX_DIST):
    """Remove all candidates whose distance exceeds a threshold.
 
    Since candidates are sorted by distance, the result is always a prefix
    of the input. An empty result means "no word" for this window (e.g. a
    transition between two signs).
 
    Args:
        candidates (list[tuple[str, float]]): Output of
            KNN.predict_candidates, sorted by ascending distance.
        max_dist (float, optional): Maximum allowed distance (inclusive).
            Defaults to DEFAULT_MAX_DIST.
 
    Raises:
        ValueError: If max_dist is negative.
 
    Returns:
        list[tuple[str, float]]: Candidates with distance <= max_dist, in the
            original order. Empty list if no candidate is close enough.
    """
    if max_dist < 0:
        raise ValueError(f"max_dist must be non-negative, got {max_dist}")
 
    filtered = []
    for label, dist in candidates:
        if dist > max_dist:
            break
        filtered.append((label, dist))
    return filtered
 
 
def collapse_sequence(window_results):
    """Merge consecutive windows that predict the same word.
 
    Consecutive non-empty windows with the same top-1 label are merged into
    one entry. The merged entry keeps the candidate list of the window with
    the smallest top-1 distance (the most confident window).
 
    Empty windows are dropped, but act as separators: WORD, [], WORD yields
    two separate WORD entries, since this may be a real repetition.
 
    Args:
        window_results (list[list[tuple[str, float]]]): One filtered candidate
            list per window, in temporal order.
 
    Returns:
        list[list[tuple[str, float]]]: One candidate list per recognised sign,
            in temporal order. Empty list if no window contained a word.
    """
    sequence = []
    prev_label = None
 
    for candidates in window_results:
        if not candidates:
            prev_label = None
            continue
 
        label, dist = candidates[0]
        if label == prev_label:
            if dist < sequence[-1][0][1]:
                sequence[-1] = list(candidates)
        else:
            sequence.append(list(candidates))
            prev_label = label
 
    return sequence
 
 
def format_for_llm(sequence, with_distances=False):
    """Turn the collapsed sequence into a text string for the LLM prompt.
 
    Each recognised sign becomes one position, separated by " | ". The most
    likely label comes first, alternatives follow in ranked order.
 
    Examples:
        with_distances=False:  "WETTER | MORGEN (alt: MONTAG, MORGENS) | REGEN"
        with_distances=True:   "WETTER [0.08] | MORGEN [0.15] (alt: MONTAG [0.19]) | ..."
 
    Args:
        sequence (list[list[tuple[str, float]]]): Output of collapse_sequence.
        with_distances (bool, optional): Append distances so the LLM can weigh
            the alternatives. Defaults to False.
 
    Returns:
        str: Text that is inserted into the LLM prompt. Empty string if the
            sequence is empty.
    """
    def fmt(label, dist):
        return f"{label} [{dist:.2f}]" if with_distances else label
 
    positions = []
    for candidates in sequence:
        text = fmt(*candidates[0])
        if len(candidates) > 1:
            alternatives = ", ".join(fmt(*c) for c in candidates[1:])
            text += f" (alt: {alternatives})"
        positions.append(text)
 
    return " | ".join(positions)