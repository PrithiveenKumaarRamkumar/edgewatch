import numpy as np
import pytest

from edgewatch.perception.nms import decode_yolo_raw, nms_numpy, parse_hailo_nms

PERSON = [0.10, 0.20, 0.90, 0.40, 0.88]  # y0, x0, y1, x1, score


def test_list_per_class():
    out = [np.array([PERSON], np.float32)] + [np.zeros((0, 5), np.float32)] * 79
    boxes = parse_hailo_nms(out, 80, 0.5)
    assert len(boxes) == 1
    cls, score, y0, x0, y1, x1 = boxes[0]
    assert cls == 0 and score == pytest.approx(0.88)
    assert (y0, x0, y1, x1) == pytest.approx((0.1, 0.2, 0.9, 0.4))


def test_batch_of_one_wrapper():
    inner = [np.array([PERSON], np.float32), np.array([[0.5, 0.5, 0.6, 0.6, 0.3]], np.float32)]
    assert len(parse_hailo_nms([inner], 2, 0.5)) == 1


def test_dense_array():
    arr = np.zeros((80, 10, 5), np.float32)
    arr[0, 0] = PERSON
    arr[56, 3] = [0.5, 0.5, 0.7, 0.7, 0.6]  # chair
    boxes = parse_hailo_nms(arr, 80, 0.5)
    assert sorted(b[0] for b in boxes) == [0, 56]


def test_packed_by_class():
    flat = np.zeros(80 * (1 + 100 * 5), np.float32)
    flat[0] = 1  # class 0: one box
    flat[1:6] = PERSON
    # classes 1..79 have count 0 -> each is a single zero
    boxes = parse_hailo_nms(flat[: 1 + 5 + 79], 80, 0.5)
    assert len(boxes) == 1 and boxes[0][0] == 0


def test_by_score_rows():
    rows = np.array([[0.1, 0.2, 0.9, 0.4, 0.9, 0], [0.1, 0.2, 0.3, 0.4, 0.2, 2]], np.float32)
    boxes = parse_hailo_nms(rows, 80, 0.5)
    assert len(boxes) == 1 and boxes[0][0] == 0


def test_dict_single_output_and_multi_output_error():
    out = {"yolov8n/yolov8_nms_postprocess": [np.array([PERSON], np.float32)]}
    assert len(parse_hailo_nms(out, 80, 0.5)) == 1
    with pytest.raises(ValueError):
        parse_hailo_nms({"a": 1, "b": 2}, 80)


def test_nms_and_yolo_decode():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], np.float32)
    keep = nms_numpy(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
    assert keep == [0, 2]
    out = np.zeros((1, 84, 3), np.float32)
    out[0, :4, 0] = [100, 100, 50, 100]
    out[0, 4, 0] = 0.9  # person
    out[0, :4, 1] = [102, 101, 50, 100]
    out[0, 4, 1] = 0.8  # duplicate person -> suppressed
    out[0, :4, 2] = [300, 300, 40, 40]
    out[0, 4 + 56, 2] = 0.7  # chair
    b, s, c = decode_yolo_raw(out, 0.5, 0.5)
    assert list(c) == [0, 56] and b[0].tolist() == [75, 50, 125, 150]
