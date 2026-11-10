"""Phase 1: turn the 8,000 synthetic protest articles into address-candidate labels.

    python convert_synthetic.py   # writes labeled_locations/synthetic_llm.jsonl (large, not in git)

Source: synthetic data/protest_locations_synth_claude/protest_locations_synth_v1.jsonl (LLM-written articles whose
place mentions carry a role). Every street / square / building mention becomes a candidate:
  label 2  the meeting place or venue: roles event_venue, event_address, route_start, an event institution
  label 1  another place of the protest: route_end, event_area
  label 0  a place named for another reason: topic_place, and pattern matches the annotation does not cover
Cities, regions, countries and people are not address candidates and are left out.
"""
import json
from pathlib import Path

from alab import regex_candidates, ROOT, LABELS

SRC = ROOT / "synthetic data" / "protest_locations_synth_claude" / "protest_locations_synth_v1.jsonl"
PRIMARY = {"event_venue", "event_address", "route_start"}
SECONDARY = {"route_end", "event_area"}
PLACE_TYPES = {"VENUE", "INSTITUTION", "TOPIC_PLACE"}


def label_of(m):
    if not m["is_event_place"]:
        return 0
    if m["role"] in PRIMARY or m["type"] == "INSTITUTION":
        return 2
    return 1 if m["role"] in SECONDARY else 2


def convert(r):
    a = dict(title=r["title"], text=r["text"])
    cands = []
    for field, ms in (("title", r.get("title_mentions") or []), ("text", r["mentions"])):
        for m in ms:
            if m["type"] in PLACE_TYPES:
                cands.append(dict(field=field, start=m["start"], end=m["end"], text=m["text"], src="annotation",
                                  role=m["role"], label=label_of(m)))
    for c in regex_candidates(a):                       # pattern matches the annotation does not cover
        if not any(c["field"] == x["field"] and c["start"] < x["end"] and x["start"] < c["end"] for x in cands):
            cands.append(dict(c, src="regex", role="unannotated", label=0))
    cands.sort(key=lambda c: (c["field"] != "title", c["start"]))
    return dict(id=r["id"], source="synthetic_llm", split=r["split"], title=r["title"], text=r["text"],
                register=r["register"], event_city=r.get("event_city"), meeting=[c["text"] for c in cands if c["label"] == 2],
                candidates=cands)


def main():
    rows = [convert(json.loads(l)) for l in open(SRC, encoding="utf-8")]
    with open(LABELS / "synthetic_llm.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = [c["label"] for r in rows for c in r["candidates"]]
    print(f"{len(rows)} articles · {len(n)} candidates · label 2: {n.count(2)} · label 1: {n.count(1)} · label 0: {n.count(0)}"
          f" · articles without any candidate: {sum(not r['candidates'] for r in rows)}")


if __name__ == "__main__":
    main()
