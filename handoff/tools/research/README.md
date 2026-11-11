# Research scripts behind the vision-benchmark design (2026-11-10)

Throwaway checks that research agents wrote on the second laptop. They are kept so that the facts in
`docs/superpowers/specs/2026-11-10-iro-vision-benchmark-research-*.md` can be checked again, for
example before the Pi run, when newer wheels are out. They read only small pieces of remote files
(HTTP range requests), never a whole wheel or dataset, and they need only the standard library,
except `pqpages.py` (numpy and Pillow). Run them with any Python 3.11+.

| Script | What it checks | Usage |
|---|---|---|
| `wheels.py` | Which versions of a package ship Linux aarch64 wheels, and for which Python tags | save `https://pypi.org/simple/<package>/` as JSON (header `Accept: application/vnd.pypi.simple.v1+json`), then `python wheels.py listing.json [--all]` |
| `remote_zip.py` | Lists a remote wheel's files, or greps inside them, without downloading the wheel | `python remote_zip.py <wheel URL> --list` |
| `elf_align.py` | Whether every shared library in an aarch64 wheel can load on the Pi 5's 16 KB-page kernel (`kernel_2712.img`) | `python elf_align.py <wheel URL>` |
| `rows.py` | Reads rows of a Hugging Face dataset through the datasets-server API | `python rows.py <dataset> <split> <offset> <length> [config]` |
| `ferplus_check.py` | That the FER+ label rows line up with FER2013's rows by position | `python ferplus_check.py fer2013new.csv` |
| `pqpages.py` | Pulls the first PNGs out of a Parquet file to compare their pixels with the CSV mirror | `python pqpages.py <file.parquet> <reference split>` |
| `onnxtail.py` | An ONNX graph's input and output names and shapes, from bytes read off the file's end | `python onnxtail.py <tail-bytes file> ...` |

`ob_perf.py`, which read OpenBenchmarking result pages, is not kept: it reached them through a
mirror host after openbenchmarking.org refused automated fetches.
