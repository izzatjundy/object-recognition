import random

import numpy as np

from objrec.yolo import augment, promote


def _img():
    rng = np.random.RandomState(0)
    return rng.randint(0, 256, (160, 200, 3), dtype=np.uint8)


def test_degrade_keeps_shape_and_dtype():
    random.seed(1)
    np.random.seed(1)
    for _ in range(30):
        out = augment.degrade(_img(), p=1.0)
        assert out.shape == (160, 200, 3) and out.dtype == np.uint8


def test_degrade_p0_is_identity_and_p1_changes_most_images():
    img = _img()
    assert augment.degrade(img, p=0.0) is img
    random.seed(2)
    np.random.seed(2)
    changed = sum(not np.array_equal(augment.degrade(img, p=1.0), img) for _ in range(30))
    assert changed >= 25


def test_degrade_is_reproducible_with_seed():
    def go():
        random.seed(5)
        np.random.seed(5)
        return augment.degrade(_img(), p=1.0)

    assert np.array_equal(go(), go())


def test_transform_leaves_labels_alone():
    random.seed(3)
    labels = {"img": _img(), "instances": object(), "cls": np.array([[7.0]])}
    inst, cls = labels["instances"], labels["cls"]
    out = augment.WebcamDegrade(p=1.0)(labels)
    assert out["instances"] is inst and out["cls"] is cls


def test_add_to_transforms_inserts_once_before_hsv():
    class RandomHSV: ...

    class Format: ...

    class Compose:
        def __init__(self, t): self.transforms = t

    c = Compose([object(), RandomHSV(), Format()])
    augment.add_to_transforms(c, 0.8)
    augment.add_to_transforms(c, 0.8)  # idempotent
    names = [type(t).__name__ for t in c.transforms]
    assert names == ["object", "WebcamDegrade", "RandomHSV", "Format"]


def test_rebuild_wrapper_survives_close_mosaic():
    class RandomHSV: ...

    class Compose:
        def __init__(self, t): self.transforms = t

    rebuild = augment._RebuildWithDegrade(lambda hyp: Compose([RandomHSV()]), 0.8)
    assert isinstance(rebuild(None).transforms[0], augment.WebcamDegrade)


def test_promote_and_revert(tmp_path, monkeypatch):
    m = tmp_path / "models"
    (m / "yolo_cards_train").mkdir(parents=True)
    (m / "yolo_cards_webcam_train").mkdir()
    (m / "yolo_cards.pt").write_text("base")
    (m / "yolo_cards.json").write_text("{}")
    (m / "yolo_cards_train" / "test_map.json").write_text("old")
    (m / "yolo_cards_webcam.pt").write_text("new")
    (m / "yolo_cards_webcam_train" / "results.csv").write_text("r")
    monkeypatch.setattr(promote, "MODELS_DIR", m)
    monkeypatch.setattr(promote, "BACKUP", m / "baseline")

    promote.promote("cards", "webcam")
    assert (m / "yolo_cards.pt").read_text() == "new"
    assert not (m / "yolo_cards.json").exists()  # stale thresholds removed
    assert (m / "yolo_cards_train" / "results.csv").exists()
    assert not (m / "yolo_cards_train" / "test_map.json").exists()  # baseline's test score must not stay
    assert (m / "baseline" / "yolo_cards.pt").read_text() == "base"

    promote.revert("cards")
    assert (m / "yolo_cards.pt").read_text() == "base"
    assert (m / "yolo_cards.json").exists()
    assert (m / "yolo_cards_train" / "test_map.json").read_text() == "old"
