# The RPi 5 report and dashboard (2026-11-14)

The user made both from IRO's Pi run (2026-11-13), outside this repo, in `C:\Users\ramkumar.pri\Downloads\IRO\`
on the second laptop. Copies are kept here so the next machine has them.

- **`IRO_RPi5_Interactive_Benchmarks.html`:** the user's interactive dashboard, unchanged.
  - The same bytes are `index.html` in the public repo
    [`PrithiveenKumaarRamkumar/EdgeCNNLatency`](https://github.com/PrithiveenKumaarRamkumar/EdgeCNNLatency)
    (`main`, commit 30c09ab).
  - GitHub Pages serves it at https://prithiveenkumaarramkumar.github.io/EdgeCNNLatency/. It was checked byte for
    byte on 2026-11-14.
  - Its 22 rows match [`../bench/vision-bench-2026-11-12/pi-2026-11-13/tables.md`](../bench/vision-bench-2026-11-12/pi-2026-11-13/tables.md).
  - Commit to that repo under the GitHub noreply address, since it is public.
- **`IRO_RPi5_Report_with_Interactive_Companion.docx`:** the user's report, final version, with Claude's additions
  of 2026-11-14:
  - a "Public dashboard" link at the top;
  - "Open the public dashboard" under "Public dashboard destination", whose publication status now says the page
    is live;
  - the user's pasted consensus questions, word for word, as the section "Consensus questions (November 13,
    2026)". Its table is in Courier New, so the columns line up.

  It passed the docx skill's `validate.py --original` check, and its pages were checked as Word renders them.
  On the second laptop it replaced the original in `Downloads\IRO` on 2026-11-14, once Word had closed the
  file, and the earlier `_edited` build there was deleted. `edit_report.py` asserts that each passage it
  replaces appears exactly once, so it stops on a report that already has the additions.
- **`edit_report.py` and `repack.py`:** how the additions were made, on the unpacked original:

  ```bash
  python -c "import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" original.docx unpacked
  python edit_report.py unpacked live              # or "pending", before the page is live
  python repack.py unpacked original.docx out.docx # the original's entry order and compression
  ```

The question 3 answer shown in the pasted dialog record, "Keep both switchable", is the one that stands (3b). The
user confirmed it on 2026-11-14 ([`../requests/2026-11-14-dashboard-and-question-3.md`](../requests/2026-11-14-dashboard-and-question-3.md)).
