# IRO vision benchmark: research notes on FER data and models

Written on 2026-11-10 on the second laptop by a research agent, as input to
[the design](2026-11-10-iro-vision-benchmark-design.md). Kept as reported, apart from this header
and the last paragraph. Sizes, versions and links were true that day: recheck them before relying
on them.

## FER benchmark sources for the Pi 5 companion robot: verified list (checked 2026-11-10)

**Bottom line**
- **FER2013 with the original split and order is available without a Kaggle login.** The three usable Hugging Face mirrors below keep the original row order, so the FER+ labels line up by row position. I checked this with label sequences and pixel comparisons, not just the dataset cards.
- **No reputable ONNX Mini-Xception exists**, and no reputable FER2013-trained MobileNetV2/V3 or EfficientNet-Lite0 weights exist either.
- **What I checked:** I verified sizes with HTTP HEAD, LFS pointers or API listings. Input and output shapes come from parsing range-read ONNX headers and tails. Where I didn't check something, it says "unverified".
- **What I fetched:** All requests were anonymous with a generic User-Agent. The largest full download was 1.6 MB; range reads were 4 MB at most.

### 1. FER2013 and FER+ sources

All mirrors are ungated. Sizes are decimal MB.

| Source | Key files (size) | Format | Stated licence | Split / Usage column | Original row order? | Conf. |
|---|---|---|---|---|---|---|
| `huggingface.co/datasets/DerrickUnleashed/FER-2013/resolve/main/fer2013.tar.gz` and `.../icml_face_data.csv` | `fer2013.tar.gz` 96,433,867 B, which contains `fer2013/fer2013.csv` (301,072,766 B, header `emotion,pixels,Usage`). `icml_face_data.csv` is 301,072,768 B (header `emotion, Usage, pixels`). Also Kaggle `train.csv` (240.7 MB) and `test.csv` (60.1 MB, no labels). | CSV of space-separated 48×48 grey pixels | MIT (uploader's tag only) | Yes, full Usage column | Yes. It is the original file: I read the tar member name, its size and the first rows via range requests. | High |
| `chitradrishti/fer2013` | `fer2013/train.csv` 241.0 MB, `val.csv` 30.1 MB, `test.csv` 30.1 MB, plus `fer2013.csv.zip` 101.3 MB | CSV with columns `Unnamed: 0` (the original row index), `emotion`, `pixels`, `Usage` | MIT (uploader) | Yes, but the names are swapped: `val.csv` is PrivateTest (rows 32,298–35,886) and `test.csv` is PublicTest (rows 28,709–32,297) | Yes. The index column is contiguous and I checked the rows at each split boundary. | High |
| `Aaryan333/fer2013_train_publicTest_privateTest` | Parquet: train 106.5 MB, publicTest 13.3 MB, privateTest 13.4 MB (`data/privateTest-00000-of-00001-4b8a0715cf1b7560.parquet`) | Parquet with lossless PNGs, stored as RGB with three identical channels; labels in FER2013 order | None stated | The split names stand in for Usage (28,709 / 3,589 / 3,589); there is no Usage column | Yes. Labels match the CSV in 9 windows of 100 rows (start, middle and end of each split), and the first 3 PNGs of every split are pixel-identical to the CSV. | High |
| `AutumnQiu/fer2013` | Parquet: train 108.7, valid 13.6, test 13.6 MB. The repo also holds 8.1 GB of unrelated zips. | Same as Aaryan333; the byte counts are identical, so it is a re-upload | None | `valid` is PublicTest, `test` is PrivateTest | Yes (same checks) | High |
| Mirrors built from the Kaggle "msambare" image-folder version: `Jeneral/fer-2013` (pickled `.pt`, 46.3 + 11.6 MB), `gulsunnciftci/fer2013`, `Piro17/fer2013test`, `clip-benchmark/wds_fer2013` (identical to `mteb/wds_fer2013`), `3una/Fer2013` (700/700 subset) | — | JPEG images | Jeneral is tagged apache-2.0; the rest state none | PublicTest and PrivateTest are merged into one 7,178-image test set. gulsunnciftci's filenames keep a `PublicTest_`/`PrivateTest_` prefix. | No. Images are sorted by class, and several use alphabetical label ids (neutral=4). They cannot be aligned with FER+. | High |
| Not the original split: `abhilash88/fer2013-enhanced` (re-split, keeps a `usage` column), `MoKhaa/FER2013` (cleaned, 33,303 rows), `SmolVEncoder/fer2013` (train only) | — | — | — | — | — | Medium |
| **FER+ labels:** `https://raw.githubusercontent.com/microsoft/FERPlus/master/fer2013new.csv` | 1,602,762 B | CSV, LF line endings. Columns: `Usage, Image name, neutral, happiness, surprise, sadness, anger, disgust, fear, contempt, unknown, NF`. These are vote counts, 10 per row (one row has 9). | MIT, © Microsoft (`LICENSE.md`); the repo is archived | 35,887 rows; Usage switches at rows 28,709 and 32,298, exactly as in FER2013 | Row-aligned. The FER+ majority vote equals the FER2013 label in 59–67 of every 100 rows, versus 14–24 when offset by one row. | High |

### 2. Pretrained weights

| Item | URL and size | Format and licence | Input | Output, classes, training data | Conf. |
|---|---|---|---|---|---|
| **a. Mini-Xception** | `https://raw.githubusercontent.com/oarriaga/face_classification/master/trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5`, 872,856 B. Plain git, not LFS. sha256 `59534287…99ea0e`. | Keras-2 HDF5 holding the full model, training config and optimizer state. About 58k parameters (counted from the embedded config). MIT. | 64×64×1 grey. FER2013's 48×48 is resized with `cv2.resize`, then scaled `(x/255−0.5)×2`, giving [−1, 1]. | Softmax over 7 classes in FER2013 order (angry, disgust, fear, happy, sad, surprise, neutral). Trained on FER2013 rows 0–28,708. **No reputable ONNX version:** the only HF upload (`GeorgiaCh96/mini_XCEPTION`) contains just a .py file, and the PINTO zoo has none. | High |
| **b. FER+ VGG13 (ONNX zoo)** | `emotion-ferplus-8.onnx`: 35,040,571 B, opset 8. `emotion-ferplus-12-int8.onnx`: 19,300,656 B, opset 12. Download from `https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx` (and `.../emotion-ferplus-12-int8/...`). The GitHub LFS copies under `media.githubusercontent.com/media/onnx/models/main/validated/vision/body_analysis/emotion_ferplus/model/` have the same sha256. Variants -7 and -2 also exist. | ONNX exported from CNTK. The int8 file was made with Intel Neural Compressor and **quantises only the 3 fully connected layers (QLinearMatMul); all 10 convolutions stay fp32.** There is no QDQ variant. The model README says MIT; the HF metadata says apache-2.0. | `Input3`, shape [1,1,64,64] float, batch fixed at 1. Feed raw 0–255 grey values: the graph itself computes (x−127.5)/255 (I read these constants from the file). | `Plus692_Output_0`, [1,8] logits; apply softmax yourself. Classes: neutral, happiness, surprise, sadness, anger, disgust, fear, contempt. Trained on FER+ labels in cross-entropy mode; about 8.76M parameters. | High |
| **c. HSEmotion / EmotiEffLib** | `https://github.com/sb-ai-lab/EmotiEffLib/raw/main/models/affectnet_emotions/onnx/<name>.onnx` (the old av-savchenko repo redirects here). Sizes: `enet_b0_8_best_afew` and `enet_b0_8_best_vgaf` 16,039,595 B each; `enet_b0_8_va_mtl` 16,049,834 B; `enet_b2_8` 30,779,724 B; `enet_b2_7` 30,774,088 B; `mbf_va_mtl` (MobileFaceNet) 8,251,681 B; `mobilevit_va_mtl` 39,424,166 B. The only "MobileNet" is Keras `mobilenet_7.h5` (14.2 MB; its preprocessing is unverified). | ONNX, Apache-2.0. The README says there is no limit on commercial use. | `input`, shape [batch,3,H,W], RGB. H is 224 for B0 and MobileViT, 260 for B2, 112 for MBF. Scale x/255, then ImageNet mean/std (MBF uses mean=std=0.5). | 8 logits: Anger, Contempt, Disgust, Fear, Happiness, Neutral, Sadness, Surprise. `enet_b2_7` drops Contempt. The `_va_mtl` models output 10 values: the 8 logits plus valence and arousal (their order is unverified). Pretrained on VGGFace2 for face identification, then fine-tuned on AffectNet. A third-party LiteRT conversion (`litert-community/HSEmotion-B0-LiteRT`, 8.3 MB fp16) reports **24.8 ms p50 on a Pi 5** (XNNPACK, 4 threads); unverified. | High |
| **d. FER2013-trained MobileNet / EfficientNet-Lite0** | **None reputable.** Only individual HF uploads with no evaluation provenance, e.g. `iamnotpalak/personapath-mobilenetv2-emotion-fer2013`, or `Syriusz/rb-emotion-recognition-mobilenet` (self-reported accuracy 0.52). Closest reputable small models are listed in the next three cells. | **OpenCV Zoo MobileFaceNet** (trained on RAF-DB): `https://huggingface.co/opencv/facial_expression_recognition/resolve/main/facial_expression_recognition_mobilefacenet_2022july.onnx`, 4,791,892 B; `_int8` 1,364,007 B; `_int8bq` 1,376,702 B. Apache-2.0. | Input `data`, [1,3,112,112] RGB, face aligned to 5 landmarks, scaled (x/255−0.5)/0.5. Output `label`, [1,7]: angry, disgust, fearful, happy, neutral, sad, surprised. | High |
|  | — | **deepface FER2013 CNN** (MIT; not a MobileNet): `https://github.com/serengil/deepface_models/releases/download/v1.0/facial_expression_model_weights.onnx`, 5,947,004 B. Also `.pth` 5,949,382 B and `.h5` 5,977,392 B. | Input [batch,48,48,1] (channels last), grey scaled to [0,1]. Output 7 probabilities in FER2013 order. | **Intel OMZ `emotions-recognition-retail-0003`:** OpenVINO IR only, not ONNX. FP32 `.bin` is 9,930,028 B. Trained on AffectNet, 5 classes, 64×64 BGR input. | Medium |
| **e. ImageNet weights for fine-tuning** | `https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth`: 10,306,551 B, 2.54M params, top-1 67.668. `mobilenet_v2-b0353104.pth` (V1): 14,212,972 B, top-1 71.878. `mobilenet_v2-7ebf99e0.pth` (V2): 14,258,573 B, top-1 72.154. | torchvision code is BSD-3-Clause; its README says the weights may carry the training dataset's (ImageNet's) terms. Preprocessing: resize 256 (232 for V2), crop 224, ImageNet mean/std. | HF hub id **`timm/tf_efficientnet_lite0.in1k`**: `model.safetensors` 18,802,812 B. Apache-2.0. 4.65M params, 0.4 GMACs, top-1 74.846. Input 224, bicubic, crop_pct 0.875, mean=std=0.5. | An alternative is `timm/efficientnet_lite0.ra_in1k`: same size, top-1 75.488, ImageNet mean/std. | High |

### 3. Published accuracy, for comparing measured numbers with claims

| Model | Reported | Evaluation set | Citation |
|---|---|---|---|
| Mini-Xception | 66% | FER2013 rows 28,709–35,886 (PublicTest + PrivateTest). The training code also used these rows to pick the checkpoint, so the figure is optimistic. | Arriaga et al. 2017, arXiv:1710.07557; repo README |
| FER+ VGG13 | 84.72 ± 0.24% in the zoo model's cross-entropy mode. Other modes: probabilistic label drawing 84.99, majority vote 83.85, multi-label 83.97 (5 runs each). | FER+ test set (FER+ labels, 8 classes). Not comparable with FER2013; no figure published for the int8 file. | Barsoum et al., ICMI 2016, arXiv:1608.01041, Table 1 |
| HSEmotion | No FER2013 figure. AffectNet accuracy (8-class / 7-class): b0_afew 60.95/64.63, b0_vgaf 61.32/64.57, b0_va_mtl 61.93/64.94, b2_8 63.03/66.29, b2_7 –/66.34, mobilenet_7 –/64.71 | AffectNet validation | EmotiEffLib README; Savchenko et al., IEEE TAC 2022 |
| OpenCV Zoo MobileFaceNet | 88.27% | RAF-DB | opencv_zoo README (Jiang et al., IEEE TAC 2021) |
| Intel OMZ | 70.20% | AffectNet validation subset, 5 classes, 2,500 images | OMZ model card |
| deepface CNN | 57.43% | PublicTest. The tutorial describes the same architecture but doesn't say the released weights are this run. | sefiks.com, 2018 |
| ViT reference (`trpakov/vit-face-expression`, 343 MB, Apache-2.0) | 71.16% | PublicTest + PrivateTest | HF model card |
| Reference points | Human 65 ± 5%. Kaggle winner 71.162% on PrivateTest. Single CNNs: VGG 72.7%, ResNet 72.4%; ensemble 75.2%. | — | Goodfellow et al. 2013 (arXiv:1307.0414); Tang 2013 (arXiv:1306.0239); Pramerdorfer & Kampel 2016 (arXiv:1612.02903) |
| **Commonly cited best single model** | **73.28%** (VGG), the figure usually quoted as single-network state of the art without extra data. Higher single-model claims: Segmentation VGG-19 75.97%; EmoNeXt-XLarge 76.12% (not independently reproduced). Best ensemble: ResMaskingNet + 6 at 76.82% (its single model: 74.14%). | Test split | Khaireddin & Chen 2021 (arXiv:2105.03588); Vignesh et al. 2023 (Int. J. Inf. Technol. 15:1777); El Boudouri & Bohi (arXiv:2501.08199); Pham et al., ICPR 2020 |
| Majority-class baseline | 24.5% (Happy, 879 of 3,589) | PrivateTest | Viewer statistics |

### Caveats
- **Licensing**
  - FER2013 has no explicit licence. It is Kaggle competition data built from web-scraped images, and the MIT/Apache tags on the HF mirrors are just what the uploaders claimed.
  - The FER+ labels are MIT.
  - The AffectNet-trained models (HSEmotion, Intel) and the RAF-DB-trained OpenCV model are Apache-2.0, but those datasets' own terms are research-only. I didn't re-check those terms.
- **Split-name traps**
  - chitradrishti's `val.csv` is PrivateTest.
  - AutumnQiu's `valid` is PublicTest.
  - `torchvision.datasets.FER2013(split="test")` returns PublicTest and PrivateTest together, so filter on Usage yourself.
  - torchvision lists MD5s you can check a full download against: `fer2013.csv` `f8428a1edbd21e88f42c73edd2a14f95`, `icml_face_data.csv` `b114b9e04e6949e5fe8b6a98b3892b1d`.
- **FER+ alignment**
  - Align by row position, never by "Image name". After row 59 the names no longer match the row index, and 173 rows have no name at all.
  - Four names appear twice. One is in PrivateTest: `fer0033120.png` at rows 33,200 and 34,334.
  - Microsoft's own conversion script writes images by name, so it pairs row 34,334's non-face image with row 33,200's votes. That leaves one mislabelled test image.
  - After the repo's majority-vote filter, 3,153 PrivateTest images remain.
- **Class mapping:** the class order differs on every model (see section 2). Drop contempt when scoring 7-class FER2013. The Intel model has only 5 classes.
- **Domain mismatch:** the HSEmotion, OpenCV and Intel models expect colour face crops of 64–260 px. On upscaled 48×48 grey FER2013 images you are measuring how well they transfer, not their published accuracy.
- **Porting Mini-Xception to PyTorch:** match Keras's BN epsilon (1e-3 rather than PyTorch's 1e-5). The first two 3×3 convs use no padding. The 3×3 stride-2 "same" max-pooling pads only the bottom and right, so PyTorch's symmetric `padding=1` would be off by one pixel. Separable convs are depthwise then pointwise, with no bias.
- **Pickled files:** `Jeneral/*.pt` and the HSEmotion `.pt` files are pickles, which can run code when loaded. According to the LiteRT conversion's model card, the HSEmotion `.pt` forward pass also breaks under current timm. Use the ONNX or safetensors files instead.
- **ONNX zoo hosting:** the zoo says GitHub LFS downloads ended on 1 July 2025, but they still answered today. Use the HF `onnxmodelzoo` copies, which have the same sha256.
- **Training environment:** `.venv-torch` has torch 2.15.0+cpu only, with no numpy, torchvision, timm or h5py. The newest torchvision is 0.29.2 (a py3-none Windows wheel requiring torch≥2.14); I haven't confirmed it works with torch 2.15. h5py 3.16.0 has Python 3.14 Windows wheels.
- **Unverified:**
  - the Intel `.xml` files (I only checked the `.bin`)
  - the valence/arousal output order of the HSEmotion multi-task models
  - the Google Drive links for the ResMaskingNet weights
  - which test split EmoNeXt and Segmentation VGG-19 report on
  - the Pi 5 LiteRT latency
  - whether FER2013 has duplicate images across splits (within each 1,000 rows, 1–3 images are exact duplicates)

The second laptop's local copies of the FER+ label file and the Mini-Xception weights were not
kept: download them again from the URLs above. The verification scripts (`rows.py`, `pqpages.py`,
`onnxtail.py`, `ferplus_check.py`) are in [`handoff/tools/research/`](../../../handoff/tools/research/).

**Correction (2026-11-11).** The Caveats above say Mini-Xception's 3×3 stride-2 "same" max-pooling pads
only the bottom and right. That is true on even sizes only. TensorFlow's SAME rule pads bottom/right only
on even sizes; on odd sizes it pads one pixel each side (total padding max((out − 1) × stride + k − in, 0),
the smaller half before). The third module pools a 15×15 map, so it is padded on both sides there. The
NumPy reference (`src/edgewatch/emotion/mini_xception.py`) and the ONNX port follow the full rule: the
port matches the reference to 1e-6 and scores 65.5% on PublicTest against the published 66%.
