"""Lightweight, fully-local meeting summary -- standard library only.

No cloud, no ML model, no extra dependencies. Produces:
  - meeting stats (duration, who spoke how much)
  - key points  (extractive: sentences scored by salient-word frequency)
  - action items (sentences containing commitment/assignment cues)
  - open questions

It's heuristic, not an LLM, but gives a useful at-a-glance recap that stays
entirely on your machine.
"""

from __future__ import annotations

import re

STOPWORDS = set(
    """a an the and or but if then else of to in on at for with from by as is are was were
    be been being it its this that these those i you he she we they me him her us them my your
    our their his hers ours theirs do does did done have has had having will would can could
    should shall may might must not no yes so just like get got go going gonna want need know
    think really very much more most some any all out up down so what when where who whom which
    how why okay ok yeah yep nope um uh ah well right sure thanks thank please hello hi hey
    about into over than too also even still back here there now today""".split()
)

ACTION_CUES = [
    "i'll", "we'll", "i will", "we will", "let's", "lets", "need to", "needs to",
    "have to", "has to", "should", "must", "action item", "action", "to-do", "todo",
    "follow up", "follow-up", "assign", "responsible", "take care of", "make sure",
    "send", "schedule", "set up", "set-up", "deadline", "by tomorrow", "by friday",
    "by monday", "next week", "due", "owner", "i can", "we can", "i'm going to",
    "we're going to", "circle back", "reach out",
]


def _sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 0]


def _word_freq(text: str):
    words = re.findall(r"[a-zA-Z']+", text.lower())
    freq = {}
    for w in words:
        if w in STOPWORDS or len(w) <= 2:
            continue
        freq[w] = freq.get(w, 0) + 1
    return freq


def _key_points(full_text: str, max_points: int = 7):
    sents = _sentences(full_text)
    if not sents:
        return []
    freq = _word_freq(full_text)
    if not freq:
        return sents[:max_points]
    scored = []
    for i, s in enumerate(sents):
        words = re.findall(r"[a-zA-Z']+", s.lower())
        if len(words) < 4:
            continue
        score = sum(freq.get(w, 0) for w in words) / (len(words) ** 0.5)
        scored.append((score, i, s))
    scored.sort(reverse=True)
    top = sorted(scored[:max_points], key=lambda x: x[1])  # restore chronological order
    return [s for _, _, s in top]


def _action_items(lines):
    items = []
    for speaker, text in lines:
        for sent in _sentences(text):
            low = sent.lower()
            if any(cue in low for cue in ACTION_CUES) and len(sent.split()) >= 3:
                items.append(f"({speaker}) {sent}")
    # de-dupe preserving order
    seen, out = set(), []
    for it in items:
        k = it.lower()
        if k not in seen:
            seen.add(k)
            out.append(it)
    return out[:12]


def _questions(lines):
    qs = []
    for speaker, text in lines:
        for sent in _sentences(text):
            if sent.endswith("?") and len(sent.split()) >= 3:
                qs.append(f"({speaker}) {sent}")
    seen, out = set(), []
    for q in qs:
        k = q.lower()
        if k not in seen:
            seen.add(k)
            out.append(q)
    return out[:8]


def build_summary(lines, duration_seconds: float | None = None) -> str:
    """lines: list of (speaker, text). Returns a formatted summary string."""
    if not lines:
        return "No speech was transcribed, so there is nothing to summarize."

    full_text = " ".join(t for _, t in lines)
    per_speaker_words = {}
    for speaker, text in lines:
        per_speaker_words[speaker] = per_speaker_words.get(speaker, 0) + len(text.split())
    total_words = sum(per_speaker_words.values()) or 1

    out = []
    out.append("MEETING SUMMARY")
    out.append("=" * 50)

    # Stats
    if duration_seconds:
        mins = int(duration_seconds // 60)
        secs = int(duration_seconds % 60)
        out.append(f"Duration: {mins}m {secs}s")
    out.append(f"Total words: {total_words}")
    talk = ", ".join(
        f"{spk} {round(100 * w / total_words)}%"
        for spk, w in sorted(per_speaker_words.items(), key=lambda x: -x[1])
    )
    out.append(f"Talk time (by words): {talk}")
    out.append("")

    # Key points
    out.append("KEY POINTS")
    out.append("-" * 50)
    kps = _key_points(full_text)
    if kps:
        for kp in kps:
            out.append(f"  • {kp}")
    else:
        out.append("  (none detected)")
    out.append("")

    # Action items
    out.append("ACTION ITEMS / FOLLOW-UPS")
    out.append("-" * 50)
    actions = _action_items(lines)
    if actions:
        for a in actions:
            out.append(f"  ☐ {a}")
    else:
        out.append("  (none detected)")
    out.append("")

    # Questions
    qs = _questions(lines)
    if qs:
        out.append("OPEN QUESTIONS")
        out.append("-" * 50)
        for q in qs:
            out.append(f"  ? {q}")
        out.append("")

    out.append("(Auto-generated locally — please review for accuracy.)")
    return "\n".join(out)
