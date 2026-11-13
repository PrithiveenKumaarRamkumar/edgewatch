import warnings

import numpy as np
import pytest

from edgewatch.bench.vision_data import FerData
from edgewatch.bench.vision_metrics import (
    classification_metrics,
    score_fer2013,
    score_ferplus,
    to_label_set,
)
from edgewatch.emotion.classifier import EMOTIONS, FERPLUS_LABELS

HSEMOTION = ("Anger", "Contempt", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise")


def test_to_label_set_reorders_and_drops_contempt():
    labels = tuple(w.lower() for w in HSEMOTION)
    labels = tuple({"anger": "angry", "happiness": "happy", "sadness": "sad"}.get(w, w) for w in labels)
    probs = np.zeros((2, 8))
    probs[0, labels.index("happy")] = 0.6
    probs[0, labels.index("contempt")] = 0.2
    probs[0, labels.index("sad")] = 0.2
    probs[1, labels.index("angry")] = 1.0
    out = to_label_set(probs, labels, EMOTIONS)
    assert out.shape == (2, 7)
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
    assert out[0, EMOTIONS.index("happy")] == pytest.approx(0.75)
    assert out[0, EMOTIONS.index("sad")] == pytest.approx(0.25)
    assert out[1, EMOTIONS.index("angry")] == pytest.approx(1.0)


def test_to_label_set_refuses_a_missing_class():
    with pytest.raises(ValueError):
        to_label_set(np.full((1, 7), 1 / 7), EMOTIONS, FERPLUS_LABELS)


def test_metrics_on_a_hand_checked_example():
    y = np.array([0, 0, 1, 1])
    probs = np.array([[.9, .1], [.6, .4], [.3, .7], [.8, .2]])
    m = classification_metrics(y, probs, ("a", "b"))
    assert m["n"] == 4
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["confusion"] == [[2, 0], [1, 1]]
    assert m["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)
    assert m["mean_top_p"] == pytest.approx(0.75)
    assert m["ece"] == pytest.approx(0.4)
    assert m["per_class_recall"] == {"a": 1.0, "b": 0.5}


def test_unsupported_class_has_none_recall_and_is_not_in_macro_f1():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = classification_metrics(np.array([0, 0]), np.array([[1.0, 0, 0], [0, 1.0, 0]]), ("a", "b", "c"))
    assert m["per_class_recall"] == {"a": 0.5, "b": None, "c": None}
    # class a: p=1, r=.5 -> F1 2/3; b and c have no support
    assert m["macro_f1"] == pytest.approx(2 / 3)


def test_class_with_support_but_no_predictions_scores_zero_quietly():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = classification_metrics(np.array([0, 1]), np.array([[1.0, 0], [1.0, 0]]), ("a", "b"))
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.0) / 2)


def test_norm_entropy_is_zero_for_one_hot_and_one_for_uniform():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        one_hot = classification_metrics(np.array([0, 1]), np.eye(4)[[0, 1]], tuple("abcd"))
        uniform = classification_metrics(np.array([0, 1]), np.full((2, 4), 0.25), tuple("abcd"))
    assert one_hot["mean_norm_entropy"] == pytest.approx(0.0)
    assert uniform["mean_norm_entropy"] == pytest.approx(1.0)


def test_ece_puts_top_probability_one_in_the_last_bin():
    m = classification_metrics(np.array([0, 0]), np.array([[1.0, 0], [0, 1.0]]), ("a", "b"))
    assert m["ece"] == pytest.approx(0.5)


def _data():
    # FER+ index: neutral0 happy1 surprise2 sad3 angry4 disgust5 fear6 contempt7
    fer = np.array([3, 6, 0, 1, 4], dtype=np.int8)       # EMOTIONS indices
    fp = np.array([1, 7, -1, 1, 4], dtype=np.int8)
    usage = np.array(["PrivateTest"] * 5)
    return FerData(np.zeros((5, 48, 48), np.uint8), fer, usage, fp)


def test_ferplus_scoring_of_a_7_class_model_skips_contempt_rows():
    data = _data()
    rows = np.arange(5)
    probs = np.zeros((5, 7))
    probs[0, EMOTIONS.index("happy")] = 1      # row 0: FER+ happy -> hit
    probs[1, EMOTIONS.index("fear")] = 1       # contempt row, skipped
    probs[2, EMOTIONS.index("angry")] = 1      # dropped by FER+, skipped
    probs[3, EMOTIONS.index("sad")] = 1        # FER+ happy -> miss
    probs[4, EMOTIONS.index("angry")] = 1      # FER+ angry -> hit
    m = score_ferplus(probs, EMOTIONS, data, rows)
    assert m["n"] == 3
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert len(m["confusion"]) == 7


def test_ferplus_scores_an_8_class_model_on_the_same_7_class_basis():
    data = _data()
    rows = np.array([4, 1, 2, 0])                       # shuffled subset
    p8 = np.zeros((4, 8))
    p8[0, FERPLUS_LABELS.index("angry")], p8[0, FERPLUS_LABELS.index("contempt")] = 0.6, 0.4   # row 4, FER+ angry: hit
    p8[1, FERPLUS_LABELS.index("contempt")] = 1.0                                              # row 1, FER+ contempt: skipped
    p8[2, FERPLUS_LABELS.index("neutral")] = 1.0                                               # row 2, dropped by FER+
    p8[3, FERPLUS_LABELS.index("contempt")], p8[3, FERPLUS_LABELS.index("happy")] = 0.7, 0.3   # row 0, FER+ happy
    m8 = score_ferplus(p8, FERPLUS_LABELS, data, rows)
    assert m8["n"] == 2 and m8["accuracy"] == 1.0       # row 0: contempt's 0.7 is dropped and happy renormalised to 1
    assert len(m8["confusion"]) == 7 and list(m8["per_class_recall"]) == list(EMOTIONS)
    m7 = score_ferplus(to_label_set(p8, FERPLUS_LABELS, EMOTIONS), EMOTIONS, data, rows)   # a 7-class model, same answers
    assert m7["n"] == m8["n"] and m7["confusion"] == m8["confusion"]
    for key in ("accuracy", "macro_f1", "mean_top_p", "mean_norm_entropy", "ece"):
        assert m7[key] == pytest.approx(m8[key]), key


def test_ferplus8_scores_an_8_class_model_over_all_8_classes_and_keeps_alignment():
    from edgewatch.bench.vision_metrics import score_ferplus8

    data = _data()
    rows = np.array([4, 1, 2, 0])                       # shuffled subset
    probs = np.zeros((4, 8))
    probs[0, FERPLUS_LABELS.index("angry")] = 1         # row 4 hit
    probs[1, FERPLUS_LABELS.index("contempt")] = 1      # row 1 hit
    probs[2, FERPLUS_LABELS.index("neutral")] = 1       # row 2 dropped
    probs[3, FERPLUS_LABELS.index("sad")] = 1           # row 0 miss
    m = score_ferplus8(probs, FERPLUS_LABELS, data, rows)
    assert m["n"] == 3
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert len(m["confusion"]) == 8
    with pytest.raises(ValueError):                     # a 7-class model has no contempt column
        score_ferplus8(np.zeros((4, 7)), EMOTIONS, data, rows)


def test_fer2013_scoring_uses_original_labels_over_7_classes():
    data = _data()
    rows = np.array([0, 1])
    probs = np.zeros((2, 8))
    probs[0, FERPLUS_LABELS.index("happy")] = 1
    probs[1, FERPLUS_LABELS.index("contempt")] = 0.5
    probs[1, FERPLUS_LABELS.index("neutral")] = 0.5
    m = score_fer2013(probs, FERPLUS_LABELS, data, rows)
    assert m["n"] == 2
    assert m["accuracy"] == pytest.approx(1.0)       # contempt mass is renormalised away
    assert len(m["confusion"]) == 7


from edgewatch.bench import vision_metrics as vm  # noqa: E402


def test_match_faces_greedy_by_score_and_ignores_invalid():
    gt = np.array([[0, 0, 10, 10], [100, 100, 110, 110], [200, 200, 210, 210]], dtype=float)
    invalid = np.array([False, False, True])
    pred = np.array([
        [1, 1, 11, 11],        # low score, also overlaps gt0
        [0, 0, 10, 10],        # high score: takes gt0
        [200, 200, 210, 210],  # hits the invalid face: ignored
        [300, 300, 310, 310],  # nothing there: false positive
    ], dtype=float)
    scores = np.array([0.5, 0.9, 0.8, 0.7])
    hit, fp = vm.match_faces(pred, scores, gt, invalid)
    assert hit.tolist() == [True, False, False]
    assert fp == 2     # the duplicate of gt0 and the empty-space box


def test_match_faces_with_no_ground_truth_or_predictions():
    hit, fp = vm.match_faces(np.zeros((2, 4)) + [0, 0, 5, 5], np.array([.9, .8]), np.zeros((0, 4)), np.zeros(0, bool))
    assert hit.shape == (0,) and fp == 2
    hit, fp = vm.match_faces(np.zeros((0, 4)), np.zeros(0), np.array([[0, 0, 5, 5.]]), np.array([False]))
    assert hit.tolist() == [False] and fp == 0


def test_recall_by_width_bins():
    widths = np.array([5, 15.9, 16, 40, 100, 500])
    hits = np.array([True, False, True, True, False, True])
    r = vm.recall_by_width(widths, hits)
    assert list(r) == ["<16", "16-32", "32-64", "64-128", "128+"]
    assert r["<16"] == {"n": 2, "recall": 0.5}
    assert r["16-32"] == {"n": 1, "recall": 1.0}
    assert r["64-128"] == {"n": 1, "recall": 0.0}
    assert r["128+"]["n"] == 1
    assert vm.recall_by_width(np.zeros(0), np.zeros(0, bool))["<16"] == {"n": 0, "recall": None}


def test_recall_by_attribute_counts_only_the_faces_the_pipeline_keeps():
    # columns: blur, expression, illumination, invalid, occlusion, pose (WIDER's order)
    attrs = np.array([[0, 0, 0, 0, 0, 0],    # clean, found
                      [2, 0, 0, 0, 0, 0],    # heavy blur, missed
                      [0, 0, 1, 0, 0, 0],    # extreme light, found
                      [1, 0, 0, 0, 1, 0],    # partly hidden (normal blur), missed
                      [0, 0, 0, 0, 2, 1],    # heavily hidden and turned, found
                      [0, 1, 0, 0, 0, 0],    # exaggerated expression: still clean, found
                      [0, 0, 0, 0, 0, 0]])   # too small for the pipeline: left out
    hits = np.array([True, False, True, False, True, True, False])
    widths = np.array([20, 20, 20, 17, 20, 20, 16.9])
    r = vm.recall_by_attribute(attrs, hits, widths, min_px=17)
    assert list(r) == ["all", "clean", "pose_atypical", "occlusion_partial", "occlusion_heavy", "illumination_extreme",
                       "blur_heavy", "expression_exaggerated"]
    assert r["all"] == {"n": 6, "recall": pytest.approx(4 / 6)}
    assert r["clean"] == {"n": 2, "recall": 1.0}
    assert r["pose_atypical"] == {"n": 1, "recall": 1.0} and r["occlusion_heavy"] == {"n": 1, "recall": 1.0}
    assert r["occlusion_partial"] == {"n": 1, "recall": 0.0} and r["blur_heavy"] == {"n": 1, "recall": 0.0}
    assert r["illumination_extreme"] == {"n": 1, "recall": 1.0}
    assert r["expression_exaggerated"] == {"n": 1, "recall": 1.0}
    assert vm.recall_by_attribute(np.zeros((0, 6)), np.zeros(0, bool), np.zeros(0), 17)["clean"] == {"n": 0, "recall": None}


def test_evaluate_detector_gives_recall_by_attribute_above_a_size_floor(tmp_path):
    import cv2

    from edgewatch.bench.vision_data import WiderImage
    from edgewatch.emotion.faces import Face

    cv2.imwrite(str(tmp_path / "a.jpg"), np.zeros((100, 200, 3), np.uint8))

    class Det:
        def input_scale(self, h, w):
            return 0.5

        def detect(self, img):
            return [Face((10, 10, 40, 40), 0.9)]

    boxes = np.array([[10, 10, 40, 40], [100, 10, 20, 20], [150, 50, 40, 40], [60, 60, 40, 40.]])
    attrs = np.array([[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1], [0, 0, 0, 1, 0, 0]])
    gt = [WiderImage("a.jpg", boxes, attrs[:, 3] > 0, attrs)]
    out = vm.evaluate_detector(Det(), tmp_path, gt, min_px=17)
    assert out["attributes_min_px"] == 17          # widths 20, 10, 20 at the detector; the invalid face is never counted
    assert out["attributes"]["all"] == {"n": 2, "recall": 0.5}
    assert out["attributes"]["pose_atypical"] == {"n": 1, "recall": 0.0}
    assert "attributes" not in vm.evaluate_detector(Det(), tmp_path, gt)                 # no floor: no attribute recall
    no_attrs = [WiderImage("a.jpg", boxes, attrs[:, 3] > 0)]
    assert "attributes" not in vm.evaluate_detector(Det(), tmp_path, no_attrs, min_px=17)


def test_face_width_px_known_values():
    assert vm.face_width_px(1.0, 70, 640) == pytest.approx(68.6, abs=0.1)
    assert vm.face_width_px(1.0, 110, 640) == pytest.approx(33.6, abs=0.1)
    assert vm.face_width_px(1.0, 70, 320) == pytest.approx(34.3, abs=0.1)
    assert len(vm.face_width_table()) == 3 * 2 * 2


def test_evaluate_detector_counts_hits_and_survives_empty_images(tmp_path):
    import cv2

    from edgewatch.bench.vision_data import WiderImage
    from edgewatch.emotion.faces import Face

    for n in ("a.jpg", "b.jpg"):
        cv2.imwrite(str(tmp_path / n), np.zeros((100, 200, 3), np.uint8))

    class Det:
        def input_scale(self, h, w):
            return 0.5

        def detect(self, img):
            return [Face((10, 10, 40, 40), 0.9), Face((150, 60, 10, 10), 0.8)]

    gt = [WiderImage("a.jpg", np.zeros((0, 4)), np.zeros(0, bool)),
          WiderImage("b.jpg", np.array([[10, 10, 40, 40.]]), np.array([False]))]
    out = vm.evaluate_detector(Det(), tmp_path, gt)
    assert out["images"] == 2 and out["faces"] == 1
    assert out["bins"]["16-32"] == {"n": 1, "recall": 1.0}    # 40 px * 0.5 = 20
    assert out["fp_per_image"] == pytest.approx((2 + 1) / 2)  # a: both; b: the small one
    assert out["ms_p50"] >= 0
    assert vm.evaluate_detector(Det(), tmp_path, gt, limit=1)["faces"] == 0


def test_person_recall_counts_images_with_a_person():
    from types import SimpleNamespace as NS

    from edgewatch.bench.vision_metrics import person_recall

    paths = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    seen = []

    def detect_fn(path):
        seen.append(path)
        if path == "c.jpg":
            return NS(detections=[NS(label="dog")])
        return NS(detections=[NS(label="person"), NS(label="dog")])

    assert person_recall(detect_fn, paths) == {"n": 4, "found": 3, "recall": 0.75}
    assert seen == paths
    assert person_recall(detect_fn, []) == {"n": 0, "found": 0, "recall": 0.0}
