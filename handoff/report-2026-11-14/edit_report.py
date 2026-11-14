"""Edit the IRO RPi 5 report's unpacked XML in place: the public dashboard link (top and the "Public dashboard
destination" section), its publication status, and the user's pasted consensus questions as a new section before
"Interactive visualization companion". Usage: python edit_report.py <unpacked dir> <status: pending|live>"""
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

U = Path(sys.argv[1])
STATUS = sys.argv[2]
URL = "https://prithiveenkumaarramkumar.github.io/EdgeCNNLatency/"
docp, relp = U / "word/document.xml", U / "word/_rels/document.xml.rels"
doc, rels = docp.read_text(encoding="utf-8"), relp.read_text(encoding="utf-8")


def one(text, old, new):
    assert text.count(old) == 1, ("expected once", old[:90])
    return text.replace(old, new)


# --- the hyperlink relationship
if URL not in rels:
    rid = "rId%d" % (max(int(n) for n in re.findall(r'Id="rId(\d+)"', rels)) + 1)
    rels = rels.replace("</Relationships>",
                        f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                        f'relationships/hyperlink" Target="{URL}" TargetMode="External"/></Relationships>')
else:
    rid = re.search(rf'Id="(rId\d+)"[^>]*Target="{re.escape(URL)}"', rels).group(1)

LINK_RPR = '<w:rPr><w:color w:val="205BCC"/><w:u w:val="single"/></w:rPr>'


def t(text):
    return f'<w:t xml:space="preserve">{escape(text)}</w:t>'


def r(text, rpr=""):
    return f"<w:r>{rpr}{t(text)}</w:r>"


def link(text):
    return f'<w:hyperlink r:id="{rid}"><w:r>{LINK_RPR}{t(text)}</w:r></w:hyperlink>'


def p(inner, ppr=""):
    return f"<w:p>{ppr}{inner}</w:p>"


# --- top of the report: the public link under "Interactive companion"
top_old = ('<w:p><w:pPr><w:spacing w:after="140"/></w:pPr><w:r><w:t>Interactive companion: browser dashboard and access '
           'instructions are included at the end of this report.</w:t></w:r></w:p>')
top_new = top_old + p(r("Public dashboard: ") + link("prithiveenkumaarramkumar.github.io/EdgeCNNLatency"),
                      '<w:pPr><w:spacing w:after="140"/></w:pPr>')
if "Public dashboard: " not in doc:
    doc = one(doc, top_old, top_new)

# --- "Public dashboard destination": repository wording, the public link, the status
doc = doc.replace("<w:t>The intended GitHub repository is EdgeCNNLatency, owned by PrithiveenKumaarRamkumar:</w:t>",
                  "<w:t>The dashboard’s GitHub repository is EdgeCNNLatency, owned by PrithiveenKumaarRamkumar:</w:t>")
repo_link = ('<w:p><w:hyperlink r:id="rId13"><w:r><w:rPr><w:color w:val="205BCC"/><w:u w:val="single"/></w:rPr>'
             '<w:t>Open the EdgeCNNLatency repository</w:t></w:r></w:hyperlink></w:p>')
if "Open the public dashboard" not in doc:
    doc = one(doc, repo_link, repo_link + p(link("Open the public dashboard")))

STATUS_TEXT = {
    "pending": ("Publication status: the dashboard was pushed to the repository’s main branch on November 14, 2026 "
                f"(commit 30c09ab). It goes live at {URL} once GitHub Pages is enabled for the main branch in the "
                "repository’s settings. Use the public link in shared copies such as the team’s Google Doc; the local "
                "link above works only beside the HTML file."),
    "live": ("Publication status: live. The dashboard is served by GitHub Pages from the repository’s main branch "
             f"(commit 30c09ab) at {URL}, verified on November 14, 2026. Use the public link in shared copies such as "
             "the team’s Google Doc; the local link above works only beside the HTML file."),
}[STATUS]
doc, n = re.subn(r"<w:p><w:r><w:t(?: xml:space=\"preserve\")?>Publication status:[^<]*</w:t></w:r></w:p>",
                 lambda m: p(r(STATUS_TEXT)), doc)
assert n == 1, n

# --- the user's pasted consensus questions, verbatim, before "Interactive visualization companion"
COMP = ('<w:p><w:pPr><w:pStyle w:val="Heading1"/><w:pageBreakBefore/></w:pPr><w:r><w:t>Interactive visualization '
        'companion</w:t></w:r></w:p>')
GAP = '<w:pPr><w:spacing w:before="240"/></w:pPr>'
INDENT = '<w:pPr><w:ind w:left="360"/></w:pPr>'
BOLD = "<w:rPr><w:b/></w:rPr>"
MONO_P = '<w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
MONO_R = '<w:rPr><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/><w:sz w:val="16"/></w:rPr>'

Q1 = ("Q1, face detector for IRO? Measured on IRO in real time (30 fps, 1 thread, faces / eldercare clip): YuNet 0.7 + "
      "FER-Plus used 57% / 47% of a core and skipped no frames. RetinaFace 0.7 used 102% / 92% and skipped frames. "
      "MediaPipe was cheapest (36% / 29%) but only finds faces out to about 1 m. On WIDER at 320 px, YuNet and "
      "RetinaFace are about equal.")
Q2 = ("Q2, pipeline settings and frame rate? On IRO, 1 OpenCV thread used 21–28% less CPU than 2, with no skipped "
      "frames. YuNet 0.7 + FER-Plus takes about half a core at 30 fps. Inside the pipeline's thread, the person check "
      "(97 ms a call) made it skip 7–10% of frames. IRO ran at its 85 °C limit with no fan. All options share "
      "opencv_threads=1, min_face_px=34, and the YOLOv8n 320 person check on 1 thread in a thread of its own.")
Q3 = ("Q3, emotion model? On IRO, FER-Plus (3.64 ms) and deepface (3.96 ms) cost the same per face, so speed no "
      "longer separates them. FER-Plus is far more accurate: 92.1% vs 69.5% on faces where both answer keys agree. It "
      "is also well calibrated, with error 0.044 vs 0.274 on FER+ labels. But it misses about a third of sad faces by "
      "FER+'s labels.")


def box(header, rows, widths):
    def cell_line(cells, centre):
        out = []
        for c, w in zip(cells, widths):
            out.append((" " + c).ljust(w) if not centre else c.center(w))
        return "│" + "│".join(out) + "│"
    rule = lambda l, m, rr: l + m.join("─" * w for w in widths) + rr
    lines = [rule("┌", "┬", "┐"), cell_line(header, True)]
    for row in rows:
        lines += [rule("├", "┼", "┤"), cell_line(row, False)]
    return lines + [rule("└", "┴", "┘")]


TABLE = box(["Setup", "CPU, faces / eldercare", "Frames skipped", "Reach"],
            [["YuNet 0.7 + FER-Plus", "57% / 47%", "none", "about 2 m"],
             ["RetinaFace 0.7 + FER-Plus", "102% / 92%", "some, on the faces clip", "about 2 m"],
             ["MediaPipe + FER-Plus (today's setup)", "36% / 29%", "none", "about 1 m"]],
            [38, 24, 25, 11])
TABLE[1] = "│                Setup                 │ CPU, faces / eldercare │     Frames skipped      │   Reach   │"  # the paste's header, verbatim
assert len(TABLE[1]) == len(TABLE[0]), (len(TABLE[1]), len(TABLE[0]))

section = [p(r("Consensus questions (November 13, 2026)"), '<w:pPr><w:pStyle w:val="Heading1"/></w:pPr>'),
           p(r("│ ● " + Q1)), p(r("→ YuNet 0.7 default (Recommended)"), INDENT),
           p(r("│ ● " + Q2)), p(r("→ Those + camera.fps=15 now (Recommended)"), INDENT),
           p(r("│ ● " + Q3)), p(r("→ Keep both switchable"), INDENT),
           p(r("· " + Q1 + " (YuNet 0.7 default (Recommended) / RetinaFace 0.7 default / Keep MediaPipe)"), GAP),
           p(r("· " + Q2 + " (Those + camera.fps=15 now (Recommended) / Those, rate limiter later / Those, 30 fps, fit "
                           "a fan)")),
           p(r("· " + Q3 + " (FER-Plus, retire deepface (Recommended) / Keep both switchable / deepface by default)")),
           p(r("Here are the three questions again, as plain text so you can answer in your own words. IRO's numbers "
               "are from today's run, which was heat-throttled throughout."), GAP),
           p(r("1. Which face detector should IRO use?", BOLD)),
           p(r("In real time on IRO (30 fps, 1 thread, faces / eldercare clip), each setup uses this much of one CPU "
               "core:"))]
section += [p(r(line, MONO_R), MONO_P) for line in TABLE]
section += [p(r("On face photos at IRO's working size, YuNet and RetinaFace find about the same share of faces. "
                "RetinaFace is clearly better only on turned faces, and only at 640 px, where it costs far more."), GAP),
            p(r("- a. YuNet at 0.7 by default, RetinaFace as the fallback, drop MediaPipe (my recommendation)")),
            p(r("- b. RetinaFace at 0.7 by default")),
            p(r("- c. Keep MediaPipe")),
            p(r("2. Settings and frame rate", BOLD)),
            p(r("Every option below also includes 1 OpenCV thread, a 34 px minimum face size, and the person check in a "
                "thread of its own:")),
            p(r("- 1 thread used 21–28% less CPU than 2 on IRO, and skipped nothing.")),
            p(r("- The person check takes 97 ms a call. Inside the main loop it made YuNet skip 7–10% of frames.")),
            p(r("- CPU isn't the limit: YuNet + FER-Plus takes about half a core at 30 fps. Heat is: IRO sat at its 85 °C "
                "limit with no fan.")),
            p(r("Options:")),
            p(r("- a. Set the camera to 15 fps now. It's a config change, and it halves vision's CPU and heat. (my "
                "recommendation)")),
            p(r("- b. Keep 30 fps, and add a detection-rate limiter in the companion branch (faces at 10–15 Hz, emotions "
                "at 8 Hz).")),
            p(r("- c. Keep 30 fps, and fix the heat in hardware with a fan and the official 27 W supply.")),
            p(r("3. Which emotion model should IRO use?", BOLD)),
            p(r("- Speed: on IRO, FER-Plus (3.64 ms) and deepface (3.96 ms) cost the same per face, so it no longer "
                "separates them.")),
            p(r("- Accuracy: FER-Plus scores 92.1% against deepface's 69.5% on faces where both sets of human labels "
                "agree.")),
            p(r("- Confidence: FER-Plus's confidence matches how often it's right; deepface is overconfident, making 424 "
                "\"fear\" calls for 83 fearful faces.")),
            p(r("- The trade-off: FER-Plus misses about a third of sad faces.")),
            p(r("Options:")),
            p(r("- a. Keep FER-Plus and retire deepface (my recommendation)")),
            p(r("- b. Keep both, switchable as today")),
            p(r("- c. Use deepface by default"))]
if "Consensus questions (November 13, 2026)" not in doc:
    doc = one(doc, COMP, "".join(section) + COMP)

docp.write_text(doc, encoding="utf-8", newline="")
relp.write_text(rels, encoding="utf-8", newline="")
print("edited:", rid, "status", STATUS, "| table lines:", len(TABLE), "| widest line:", max(len(x) for x in TABLE))
for line in TABLE:
    print(line)
