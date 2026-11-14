---
name: edgecnnlatency-dashboard
description: "Public GitHub Pages site for the user's IRO RPi 5 benchmark dashboard (repo PrithiveenKumaarRamkumar/EdgeCNNLatency, public, live since 2026-11-14) and the Word report in Downloads\\IRO that links to it"
metadata:
  type: reference
---

- **Live page:** https://prithiveenkumaarramkumar.github.io/EdgeCNNLatency/ (GitHub Pages from `main`, `/` root). The user switched Pages on on 2026-11-14; that day the page served the dashboard byte for byte (sha256 a3ef5e23…).
- **Repo:** https://github.com/PrithiveenKumaarRamkumar/EdgeCNNLatency, **public** (unlike edgewatch). `main` 30c09ab holds `index.html` (the user's `IRO_RPi5_Interactive_Benchmarks.html`, unchanged), `README.md` and `.nojekyll`. Commit there with the GitHub noreply address `99075098+PrithiveenKumaarRamkumar@users.noreply.github.com`, never the university email. `gh` isn't installed on this laptop, so repo settings (Pages) are the user's clicks.
- **The user's files:** `C:\Users\ramkumar.pri\Downloads\IRO\`: the dashboard HTML and `IRO_RPi5_Report_with_Interactive_Companion.docx`, both made by the user from IRO's numbers (all 22 dashboard rows match `handoff/bench/vision-bench-2026-11-12/pi-2026-11-13/tables.md`). On 2026-11-14 Claude added the public link and, word for word, the user's pasted consensus questions to the report.

**Why:** the user wants the dashboard shareable (e.g. in the team's Google Doc) while edgewatch stays private.
**How to apply:** publish only what the user hands over for it, and re-check the live page after each push (curl, then sha256 against `index.html`). Related: [[iro-robot-autonomy]], [[user-work-rules]].
