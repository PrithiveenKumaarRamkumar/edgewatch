# Assets that were only on the old laptop

The repo's `.gitignore` keeps weights and footage out of git. The user chose to commit these four
anyway (2026-11-09), because the old laptop is no longer available and they are hard to recreate.
They were force-added (`git add -f`). The repository is private; keep it that way while these are
in its history.

| File | Size | What | Status |
|---|---|---|---|
| `IRO_Architecture_pi.pdf` | 49 KB | "IRO Software Architecture": the robot's `~/pi` code (Vaidehi's version), the serial protocol, the 25 scenes (page 8), the roadmap | The user's team document |
| `ferplus_pd.onnx` | 0.7 MB | vicksam/fer-model's FER-Plus model (`ferplus_model_pd_best.tflite`), converted to ONNX with tf2onnx. Same answers as the `.tflite` to 4.8e-6 on 24 inputs. Copy it to `models/emotion/` | **The source repo has no license file.** Fine for the user's own robot; ask its author before using it in a product (docs/EMOTION_FER.md) |
| `VisionLearning_Project.mp4` | 3.7 MB | The eldercare team's staged fall-detection demo video. edgewatch's fall pipeline, `demo-set` and the replay benchmark use it from `~/Downloads/` | The user's team footage, of a person: do not publish |
| `faces_test.mp4` | 3.9 MB | 29 s, 1280×720, 15 fps, made from edgewatch's 20 emotion test photos. Used by `emotion bench` and `iro laya-bench` (`handoff/bench/`) | Photos of people: do not publish |

To rebuild `ferplus_pd.onnx` instead: in a separate Python 3.12 venv with TensorFlow 2.19 and
tf2onnx, run `python scripts/convert_fer_model.py --src <fer-model checkout> --out
models/emotion/ferplus_pd.onnx` (docs/EMOTION_FER.md, "Converting the FER model").
