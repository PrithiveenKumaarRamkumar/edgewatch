"""Five facial landmarks, their ordering, and five-point alignment."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from edgewatch.emotion.faces import ARCFACE_112, align_five_point, order_landmarks, similarity_transform

ROOT = Path(__file__).resolve().parent.parent
YUNET = ROOT / "models" / "emotion" / "face_detection_yunet_2023mar.onnx"
FACE_VIDEO = ROOT / "handoff" / "assets" / "faces_test.mp4"


def _matrix(angle_deg: float, scale: float, shift: tuple[float, float]) -> np.ndarray:
    a = math.radians(angle_deg)
    return np.array([[scale * math.cos(a), -scale * math.sin(a), shift[0]],
                     [scale * math.sin(a), scale * math.cos(a), shift[1]]])


def _apply(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ m[:, :2].T + m[:, 2]


def test_order_landmarks_sorts_each_pair_left_to_right():
    got = order_landmarks([(70, 50), (30, 50), (50, 70), (65, 90), (35, 90)])
    assert got == ((30, 50), (70, 50), (50, 70), (35, 90), (65, 90))


def test_similarity_transform_recovers_a_known_one():
    m = _matrix(20, 2.5, (7, -3))
    dst = _apply(m, ARCFACE_112.astype(np.float64))
    got = similarity_transform(ARCFACE_112.astype(np.float64), dst)
    assert got.shape == (2, 3)
    assert np.allclose(got, m, atol=1e-4)


def test_similarity_transform_refuses_source_points_that_coincide():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")                      # no divide-by-zero on the way to the error
        with pytest.raises(ValueError, match="coincide"):
            similarity_transform(np.full((5, 2), 7.0), ARCFACE_112.astype(np.float64))


def test_align_five_point_puts_the_eyes_on_the_template():
    import cv2

    m = _matrix(-15, 1.8, (60, 40))
    pts = _apply(m, ARCFACE_112.astype(np.float64))
    img = np.zeros((300, 300, 3), np.uint8)
    for x, y in pts[:2]:
        cv2.circle(img, (int(round(x)), int(round(y))), 1, (255, 255, 255), -1)  # 3 px dot
    out = align_five_point(img, pts)
    assert out.shape == (112, 112, 3)
    gray = out.sum(axis=2).astype(np.float32)
    for half, target in ((slice(0, 56), ARCFACE_112[0]), (slice(56, 112), ARCFACE_112[1])):
        part = gray[:, half]
        y, x = np.unravel_index(np.argmax(part), part.shape)
        x += half.start
        assert math.hypot(x - target[0], y - target[1]) <= 1.5


@pytest.mark.skipif(not (YUNET.exists() and FACE_VIDEO.exists()), reason="YuNet model or face video missing")
def test_yunet_reports_five_ordered_landmarks():
    import cv2

    from edgewatch.emotion.faces import YuNetDetector

    cap = cv2.VideoCapture(str(FACE_VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
    ok, frame = cap.read()
    cap.release()
    assert ok
    faces = YuNetDetector(YUNET).detect(frame)
    assert faces
    face = max(faces, key=lambda f: f.box[2] * f.box[3])
    assert face.landmarks is not None and len(face.landmarks) == 5
    (le, re, nose, lm, rm) = face.landmarks
    assert le[0] < re[0] and lm[0] < rm[0]
    assert max(le[1], re[1]) < min(lm[1], rm[1])


# ---- ONNX detectors (UltraFace, RetinaFace, YOLOv8n-face) ------------------------------------------

MODELS = ROOT / "models" / "emotion"
REAL_DETECTORS = {"ultraface": MODELS / "version-RFB-320.onnx", "retinaface": MODELS / "retinaface_mv1_0.25.onnx",
                  "yoloface": MODELS / "yolov8n-face-lindevs.onnx"}


def _constant_graph(path, input_shape, outputs: dict):
    """A stand-in graph whose outputs are constants, each as Constant + 0 * ReduceMean(input), so the input is read."""
    from edgewatch.decision.laya_onnx import _onnx

    onnx = _onnx()
    h, T = onnx.helper, onnx.TensorProto
    nodes = [h.make_node("ReduceMean", ["input"], ["m"], keepdims=0),
             h.make_node("Mul", ["m", "zero"], ["z"])]
    inits = [onnx.numpy_helper.from_array(np.zeros((), np.float32), "zero")]
    for name, value in outputs.items():
        inits.append(onnx.numpy_helper.from_array(np.asarray(value, np.float32), f"c_{name}"))
        nodes.append(h.make_node("Add", [f"c_{name}", "z"], [name]))
    graph = h.make_graph(nodes, "const", [h.make_tensor_value_info("input", T.FLOAT, input_shape)],
                         [h.make_tensor_value_info(n, T.FLOAT, list(np.shape(v))) for n, v in outputs.items()],
                         initializer=inits)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


def test_retinaface_priors_count_and_first_row():
    from edgewatch.emotion.onnx_faces import retinaface_priors

    p = retinaface_priors(640, 640)
    assert p.shape == (16800, 4) and len(p) == (80 * 80 + 40 * 40 + 20 * 20) * 2
    assert np.allclose(p[0], [0.00625, 0.00625, 0.025, 0.025])
    assert np.allclose(p[1], [0.00625, 0.00625, 0.05, 0.05])  # the second min size, same cell


def test_decode_retinaface_zero_offsets_return_the_priors():
    from edgewatch.emotion.onnx_faces import decode_retinaface, retinaface_priors

    w, h = 320, 256
    p = retinaface_priors(h, w)
    boxes, lm = decode_retinaface(np.zeros((len(p), 4), np.float32), np.zeros((len(p), 10), np.float32), p, w, h)
    cx, cy, pw, ph = p.T * np.array([[w], [h], [w], [h]])
    assert np.allclose(boxes, np.stack([cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2], 1), atol=1e-3)
    assert lm.shape == (len(p), 5, 2)
    assert np.allclose(lm, np.stack([cx, cy], 1)[:, None, :], atol=1e-3)


def test_ultraface_maps_normalised_boxes_to_the_frame(tmp_path):
    from edgewatch.emotion.onnx_faces import UltraFaceDetector

    path = _constant_graph(tmp_path / "uf.onnx", [1, 3, 240, 320], {
        "scores": [[[0.1, 0.9], [0.9, 0.1]]], "boxes": [[[0.25, 0.25, 0.5, 0.5], [0, 0, 0.1, 0.1]]]})
    det = UltraFaceDetector(path)
    faces = det.detect(np.zeros((720, 1280, 3), np.uint8))
    assert len(faces) == 1 and faces[0].box == (320, 180, 320, 180) and faces[0].landmarks is None
    assert det.input_scale(720, 1280) == pytest.approx(320 / 1280)


def test_retinaface_maps_boxes_and_landmarks_back_to_a_non_square_frame(tmp_path):
    from edgewatch.emotion.onnx_faces import RetinaFaceDetector, retinaface_priors

    w, h, sw, sh = 1280, 720, 640, 384          # read at 640x384 (sides rounded up to 32): sx = 2.0, sy = 1.875
    priors = retinaface_priors(sh, sw)
    centres = priors[:, :2] * [sw, sh]
    size64 = np.isclose(priors[:, 2] * sw, 64)
    i = int(np.argmin(np.where(size64, np.hypot(*(centres - [400, 150]).T), np.inf)))   # a 64 px prior near (400, 150)
    conf = np.tile(np.float32([0.99, 0.01]), (1, len(priors), 1))
    conf[0, i] = [0.1, 0.9]
    path = _constant_graph(tmp_path / "rf.onnx", [1, 3, "h", "w"], {
        "loc": np.zeros((1, len(priors), 4), np.float32), "conf": conf,
        "landm": np.zeros((1, len(priors), 10), np.float32)})              # zero offsets: the prior itself
    det = RetinaFaceDetector(path, max_side=640)
    faces = det.detect(np.zeros((h, w, 3), np.uint8))
    assert len(faces) == 1 and det.input_scale(h, w) == 0.5
    cx, cy = centres[i]
    x, y, bw, bh = faces[0].box
    assert abs(x - (cx - 32) * 2.0) <= 1 and abs(y - (cy - 32) * 1.875) <= 1
    assert abs(bw - 128) <= 1 and abs(bh - 120) <= 1                       # 64 px wide x 2.0, 64 px high x 1.875
    for lx, ly in faces[0].landmarks:
        assert abs(lx - cx * 2.0) <= 0.5 and abs(ly - cy * 1.875) <= 0.5


def test_yoloface_keypoints_follow_their_box():
    from edgewatch.emotion.onnx_faces import decode_yoloface
    from edgewatch.perception.base import letterbox

    _, scale, pad = letterbox(np.zeros((720, 1280, 3), np.uint8), (640, 640))
    cx, cy, bw, bh = 400.0, 300.0, 80.0, 100.0
    out = np.zeros((1, 20, 3), np.float32)
    out[0, :5, 0] = [cx, cy, bw, bh, 0.9]
    out[0, 5:, 0] = np.tile([cx, cy, 0.9], 5)
    faces = decode_yoloface(out, scale, pad, 1280, 720, 0.5, 0.45)
    assert len(faces) == 1 and len(faces[0].landmarks) == 5 and faces[0].eyes == tuple(faces[0].landmarks[:2])
    x, y, w, h = faces[0].box
    assert abs(x + w / 2 - (cx - pad[0]) / scale) <= 1 and abs(y + h / 2 - (cy - pad[1]) / scale) <= 1
    for lx, ly in faces[0].landmarks:
        assert abs(lx - (x + w / 2)) <= 1 and abs(ly - (y + h / 2)) <= 1
    assert decode_yoloface(out[:, :5], scale, pad, 1280, 720, 0.5, 0.45)[0].landmarks is None


@pytest.mark.skipif(not YUNET.exists(), reason="YuNet model missing")
def test_yunet_reports_the_score_threshold_it_uses():
    from edgewatch.emotion.faces import make_detector

    assert make_detector({"detector": "yunet"}, YUNET.parent).score_threshold == 0.9
    assert make_detector({"detector": "yunet", "score_threshold": 0.5}, YUNET.parent).score_threshold == 0.5


def test_mediapipe_reports_the_score_threshold_it_uses():
    pytest.importorskip("mediapipe")
    if not (MODELS / "blaze_face_short_range.tflite").exists():
        pytest.skip("BlazeFace model missing")
    from edgewatch.emotion.faces import make_detector

    det = make_detector({"detector": "mediapipe", "score_threshold": 0.6}, MODELS)
    try:
        assert det.score_threshold == 0.6
    finally:
        det.close()


def test_make_detector_new_kinds_need_their_files(tmp_path):
    from edgewatch.emotion.faces import make_detector

    for kind in ("ultraface", "retinaface", "yoloface"):
        with pytest.raises(FileNotFoundError, match="install --catalog"):
            make_detector({"detector": kind}, tmp_path)
    with pytest.raises(FileNotFoundError, match="install --catalog"):
        make_detector({"detector": "yunet", "yunet_model": "face_detection_yunet_2023mar_int8.onnx"}, tmp_path)


@pytest.mark.skipif(not (FACE_VIDEO.exists() and all(p.exists() for p in REAL_DETECTORS.values())),
                    reason="detector models or face video missing")
def test_real_onnx_face_detectors_find_the_test_face():
    import cv2

    from edgewatch.emotion.faces import make_detector

    cap = cv2.VideoCapture(str(FACE_VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
    ok, frame = cap.read()
    cap.release()
    assert ok
    height, width = frame.shape[:2]
    for kind in REAL_DETECTORS:
        det = make_detector({"detector": kind}, MODELS)
        faces = det.detect(frame)
        assert faces, kind
        for f in faces:
            x, y, w, h = f.box
            assert 0 <= x and 0 <= y and x + w <= width and y + h <= height and w > 0 and h > 0, (kind, f.box)
        assert det.input_scale(height, width) > 0
    rf = make_detector({"detector": "retinaface"}, MODELS)
    rgb = cv2.resize(frame, (640, 384)).astype(np.float32) - np.float32([104, 117, 123])
    _, conf, _ = rf.session.run(None, {rf.input_name: rgb.transpose(2, 0, 1)[None]})
    assert np.allclose(conf.sum(-1), 1.0, atol=1e-3)


@pytest.mark.skipif(not (FACE_VIDEO.exists() and (MODELS / "face_detection_yunet_2023mar_int8.onnx").exists()),
                    reason="YuNet int8 model or face video missing")
def test_yunet_int8_is_selectable_by_file_name():
    import cv2

    from edgewatch.emotion.faces import make_detector

    cap = cv2.VideoCapture(str(FACE_VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
    ok, frame = cap.read()
    cap.release()
    assert ok
    # int8 scores this face 0.89, under the default 0.9 threshold: the quantised model needs its own threshold
    det = make_detector({"detector": "yunet", "yunet_model": "face_detection_yunet_2023mar_int8.onnx",
                         "score_threshold": 0.5}, MODELS)
    faces = det.detect(frame)
    assert faces and faces[0].landmarks is not None and det.input_scale(*frame.shape[:2]) == 0.5


@pytest.mark.skipif(not REAL_DETECTORS["yoloface"].exists(), reason="YOLO-face model missing")
def test_catalog_yoloface_landmark_flag_matches_the_file():
    from edgewatch.emotion.catalog import DETECTORS
    from edgewatch.emotion.classifier import ort_session

    channels = ort_session(REAL_DETECTORS["yoloface"]).get_outputs()[0].shape[1]
    assert (channels == 20) == DETECTORS["yoloface"].landmarks
