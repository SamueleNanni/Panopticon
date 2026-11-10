"""Phase 1: review sheets for the real articles, and the labels written back from them.

    python labeling.py new_sheets      # the same, only for articles not labelled yet
    python labeling.py sheets          # cache/sheet_*.txt: one block per article, candidates numbered with context
    python labeling.py apply FILE      # read a label file (format below) into labeled_locations/real_labels.jsonl
    python labeling.py stats

Label definition (same as the synthetic sets)
  2  the meeting place: where people gather, the venue of a sit-in / presidio, the start of a march, the building
     being picketed
  1  another place of the protest: the end or a stage of a march, a wider area ("centro storico")
  0  every other candidate: institutions acting, past or other towns' protests, offices, traffic, topics
  The text decides, not the seed agent: an address the agent knew from elsewhere is not a label.

Label file format, one line per article:
  <id> | 2=<candidate numbers> | 1=<numbers> | miss=<exact text in the article> | none | note=<free text>
  e.g.  seed:12 | 2=1 | 1=3            daily:401 | none            seed:40 | miss=Piazza Capranica
Candidates not listed are 0. 'none' = the text names no meeting place. 'miss' = it does, but no candidate caught it.
"""
import json
import re
import sys
from datetime import date

from alab import CACHE, LABELS, candidates, gold_list, load_real, string_match

OUT = LABELS / "real_labels.jsonl"
CTX = 55


def context(a, c):
    s = a[c["field"]]
    left = s[max(0, c["start"] - CTX):c["start"]].replace("\n", " ")
    right = s[c["end"]:c["end"] + CTX].replace("\n", " ")
    return f"…{left}[[{s[c['start']:c['end']]}]]{right}…"


def block(a):
    cands = candidates(a)
    hint = a.get("gold_address") or "-"
    lines = [f"## {a['id']} | {a['source']} | town: {a.get('city') or '-'} | agent address: {hint}",
             f"   TITLE: {a['title'][:150]}"]
    for i, c in enumerate(cands, 1):
        auto = " <AGENT>" if any(string_match(g, c["text"]) for g in gold_list(a)) else ""
        lines.append(f"   {i:>2} [{c['src'][:3]}{'' if c['gliner'] is None else ' %.2f' % c['gliner']}] {context(a, c)}{auto}")
    if not cands:
        lines.append("   (no candidates)  text start: " + a["text"][:200].replace("\n", " "))
    if gold_list(a) and not any(string_match(g, c["text"]) for g in gold_list(a) for c in cands):
        for g in gold_list(a):                       # the agent's address is in the text but no candidate caught it
            for field in ("title", "text"):
                k = a[field].lower().find(g.lower())
                if k >= 0:
                    s = a[field]
                    lines.append(f"   AGENT ADDRESS IN TEXT, NOT A CANDIDATE: …{s[max(0, k - CTX):k + len(g) + CTX]}…".replace("\n", " "))
                    break
            else:
                continue
            break
    return "\n".join(lines)


def sheets(per_sheet=60, only_new=False):
    """only_new: sheets for the articles not labelled yet, numbered after the existing label sheets."""
    arts = load_real()
    first = 0
    if only_new:
        done = {json.loads(l)["id"] for l in open(OUT, encoding="utf-8")} if OUT.exists() else set()
        arts = [a for a in arts if a["id"] not in done]
        first = len(list((LABELS / "label_sheets").glob("sheet_*.txt")))
    for k in range(0, len(arts), per_sheet):
        part = arts[k:k + per_sheet]
        (CACHE / f"sheet_{first + k // per_sheet:02d}.txt").write_text("\n\n".join(block(a) for a in part), encoding="utf-8")
    print(f"{len(arts)} articles in {(len(arts) + per_sheet - 1) // per_sheet} sheets from sheet_{first:02d} -> {CACHE}")


LINE = re.compile(r"^(?P<id>[\w:]+)\s*(?P<rest>\|.*)?$")


def parse(line):
    m = LINE.match(line.strip())
    if not m:
        return None
    lab = dict(id=m["id"], label2=[], label1=[], miss=None, none=False, note=None)
    for part in (m["rest"] or "").split("|"):
        part = part.strip()
        if part.startswith("2="):
            lab["label2"] = [int(x) for x in part[2:].split(",") if x.strip()]
        elif part.startswith("1="):
            lab["label1"] = [int(x) for x in part[2:].split(",") if x.strip()]
        elif part.startswith("miss="):
            lab["miss"] = part[5:].strip()
        elif part == "none":
            lab["none"] = True
        elif part.startswith("note="):
            lab["note"] = part[5:].strip()
    return lab


def apply(path):
    arts = {a["id"]: a for a in load_real()}
    have = {json.loads(l)["id"]: json.loads(l) for l in open(OUT, encoding="utf-8")} if OUT.exists() else {}
    n = 0
    for line in open(path, encoding="utf-8"):
        if not line.strip() or line.startswith("#"):
            continue
        lab = parse(line)
        a = arts[lab["id"]]
        cands = candidates(a)
        for i, c in enumerate(cands, 1):
            c["label"] = 2 if i in lab["label2"] else 1 if i in lab["label1"] else 0
        if lab["miss"]:                                   # the meeting place is in the text but no candidate caught it
            for field in ("title", "text"):
                k = a[field].find(lab["miss"])
                if k >= 0:
                    cands.append(dict(field=field, start=k, end=k + len(lab["miss"]), text=lab["miss"], src="manual",
                                      gliner=None, kind="manual", label=2))
                    break
            else:
                print("miss text not found in", lab["id"], ":", lab["miss"])
        have[lab["id"]] = dict(id=a["id"], source=a["source"], url=a["url"], title=a["title"], town=a.get("city"),
                               agent_address=a.get("gold_address"),
                               meeting=[c["text"] for c in cands if c["label"] == 2], no_meeting_place=lab["none"],
                               missed_by_candidates=bool(lab["miss"]), note=lab["note"],
                               candidates=[{k: c[k] for k in ("field", "start", "end", "text", "src", "gliner", "label")}
                                           for c in cands],
                               verified=f"Claude, read from the article text, {date.today().isoformat()}")
        n += 1
    with open(OUT, "w", encoding="utf-8") as f:
        for v in have.values():
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    print(f"{n} labels applied, {len(have)} articles labelled in {OUT.name}")


def stats():
    rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    lab = [c["label"] for r in rows for c in r["candidates"]]
    from collections import Counter
    print(f"{len(rows)} articles · by source {dict(Counter(r['source'] for r in rows))}")
    print(f"meeting place named: {sum(bool(r['meeting']) for r in rows)} · none: {sum(r['no_meeting_place'] for r in rows)}"
          f" · missed by candidates: {sum(r['missed_by_candidates'] for r in rows)}")
    print(f"candidates {len(lab)} · label 2: {lab.count(2)} · label 1: {lab.count(1)} · label 0: {lab.count(0)}")


if __name__ == "__main__":
    {"sheets": sheets, "new_sheets": lambda: sheets(only_new=True), "apply": lambda: apply(sys.argv[2]), "stats": stats}[sys.argv[1]]()
