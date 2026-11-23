"""Layout checker: estimates text extents with real font metrics and reports overflow and overlaps.
python check_layout.py deck.pptx [bodoni|segoe] [safety]   (segoe stands in for the wide sans a viewer substitutes)"""
import sys
from functools import lru_cache
from pptx import Presentation
from pptx.util import Emu
from PIL import ImageFont

path = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "segoe"
safety = float(sys.argv[3]) if len(sys.argv) > 3 else (1.06 if mode == "segoe" else 1.0)
FILES = {"bodoni": ("BOD_R.TTF", "BOD_B.TTF"), "segoe": ("segoeui.ttf", "segoeuib.ttf")}


@lru_cache(maxsize=None)
def F(size, bold):
    f = FILES[mode][1 if bold else 0]
    return ImageFont.truetype("C:/Windows/Fonts/" + f, int(round(size * 10)))


def width(text, size, bold):
    return F(size, bold).getlength(text) / 10.0 * safety


def para_info(p):
    runs = [(r.text, (r.font.size.pt if r.font.size else 14), bool(r.font.bold)) for r in p.runs]
    if not runs:
        return None
    size = max(r[1] for r in runs)
    return runs, size


def wrap_lines(runs, size, maxw):
    # greedy word wrap using the dominant style of each word
    words = []
    for t, sz, b in runs:
        for i, w in enumerate(t.split(" ")):
            words.append((w, sz, b))
    lines, cur = 1, 0.0
    for w, sz, b in words:
        ww = width(w + " ", sz, b)
        if cur + ww > maxw and cur > 0:
            lines += 1
            cur = ww
        else:
            cur += ww
    return lines


prs = Presentation(path)
SW, SH = prs.slide_width, prs.slide_height
total_issues = 0
for si, slide in enumerate(prs.slides, 1):
    boxes = []
    issues = []
    for sh in slide.shapes:
        if not sh.has_text_frame or not sh.text_frame.text.strip():
            continue
        tf = sh.text_frame
        wrap = tf.word_wrap
        bw = sh.width / 12700.0
        x0, y0 = sh.left / 12700.0, sh.top / 12700.0
        need_h, maxw_req, maxlinew = 0.0, 0.0, 0.0
        align = None
        for p in tf.paragraphs:
            info = para_info(p)
            if info is None:
                need_h += 14 * 1.2
                continue
            runs, size = info
            full = sum(width(t, sz, b) for t, sz, b in runs)
            lh = (p.line_spacing / 12700.0) if (p.line_spacing and not isinstance(p.line_spacing, float)) else size * 1.2
            if wrap:
                n = wrap_lines(runs, size, bw)
                need_h += n * lh
                maxlinew = max(maxlinew, min(full, bw))
            else:
                need_h += lh
                maxlinew = max(maxlinew, full)
                maxw_req = max(maxw_req, full)
            align = p.alignment
        if not wrap and maxw_req > bw + 1:
            issues.append(f"OVERFLOW-X  {maxw_req - bw:5.0f}pt  '{tf.text[:50]}'")
        if wrap and need_h > sh.height / 12700.0 + 4:
            issues.append(f"OVERFLOW-Y  {need_h - sh.height / 12700.0:5.0f}pt  '{tf.text[:50]}'")
        # extent
        ew = maxlinew
        if align is not None and int(align) == 3:      # right
            ex0 = x0 + bw - ew
        elif align is not None and int(align) == 2:    # centre
            ex0 = x0 + (bw - ew) / 2
        else:
            ex0 = x0
        boxes.append((ex0, y0, ex0 + ew, y0 + need_h, tf.text[:40], sh.name))
        if (ex0 + ew) * 12700 > SW + 5000 or ex0 < -1:
            issues.append(f"OFF-SLIDE   '{tf.text[:50]}'")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            if ox > 3 and oy > 4:
                issues.append(f"OVERLAP     {ox:4.0f}x{oy:3.0f}pt  '{a[4]}'  <>  '{b[4]}'")
    if issues:
        print(f"--- slide {si}")
        for t in issues:
            print("  ", t)
        total_issues += len(issues)
print(f"[{mode}] total issues: {total_issues}")
