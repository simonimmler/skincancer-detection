"""Smoke tests for part A, run without the real dataset and without torch:
    python -m pytest ham10000_fewshot/tests   (from the project root)
"""
import numpy as np
import pandas as pd
import pytest

from ham10000_fewshot.splits import (CLASSES, check_data, get_frames, load_metadata, make_splits, sample_train, sample_val)
from ham10000_fewshot.metrics import compute_metrics

LESIONS = {"akiec": 60, "bcc": 90, "bkl": 150, "df": 40, "mel": 200, "nv": 900, "vasc": 45}


@pytest.fixture(scope="module")
def df():
    rng = np.random.RandomState(0)
    rows = []
    for dx, n in LESIONS.items():
        for i in range(n):
            lid = f"{dx}_{i}"
            for j in range(rng.choice([1, 1, 2, 3])):
                rows.append(dict(image_id=f"{lid}_img{j}", lesion_id=lid, dx=dx, path=f"/x/{lid}_{j}.jpg"))
    return make_splits(pd.DataFrame(rows))


def test_check_data(df):
    assert check_data(df, strict=True) is not None  # no hard errors


def test_split_is_lesion_disjoint_and_complete(df):
    sets = {s: set(df.loc[df.split == s, "lesion_id"]) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    assert df["split"].notna().all()


def test_split_proportions_per_class(df):
    for dx, n in LESIONS.items():
        l = df[df.dx == dx].groupby("split")["lesion_id"].nunique()
        assert abs(l["train"] / n - 0.6) < 0.03 and abs(l["val"] / n - 0.2) < 0.03


def test_split_is_deterministic(df):
    again = make_splits(df.drop(columns="split"))
    assert (again["split"].values == df["split"].values).all()


@pytest.mark.parametrize("k", [5, 10, 20])
def test_train_sample(df, k):
    tr = sample_train(df, k, seed=1)
    assert len(tr) == 7 * k
    assert (tr.groupby("dx").size() == k).all()
    assert tr["lesion_id"].is_unique                      # one image per lesion
    assert set(tr["split"]) == {"train"}


def test_train_sample_nested_and_seed_dependent(df):
    a5, a10, a20 = (set(sample_train(df, k, 1)["image_id"]) for k in (5, 10, 20))
    assert a5 <= a10 <= a20
    assert a5 != set(sample_train(df, 5, 2)["image_id"])
    assert a5 == set(sample_train(df, 5, 1)["image_id"])  # reproducible


def test_val_fixed_and_capped(df):
    va = sample_val(df)
    assert va["lesion_id"].is_unique and set(va["split"]) == {"val"}
    assert (va.groupby("dx").size() <= 20).all()
    assert va["image_id"].tolist() == sample_val(df)["image_id"].tolist()
    assert va.groupby("dx").size()["df"] <= 20


def test_frames_never_leak(df):
    tr, va, te = get_frames(df, 20, seed=0)
    assert not (set(tr.lesion_id) & set(te.lesion_id)) and not (set(tr.lesion_id) & set(va.lesion_id))
    assert not (set(va.lesion_id) & set(te.lesion_id))
    assert len(te) == (df.split == "test").sum()


def test_metrics_against_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.RandomState(3)
    y = rng.randint(0, 7, 500)
    p = np.where(rng.rand(500) < 0.5, y, rng.randint(0, 7, 500))
    m = compute_metrics(y, p)
    assert m["macro_f1"] == pytest.approx(sk.f1_score(y, p, average="macro"))
    assert m["balanced_acc"] == pytest.approx(sk.balanced_accuracy_score(y, p))
    assert m["accuracy"] == pytest.approx(sk.accuracy_score(y, p))
    rec = sk.recall_score(y, p, average=None)
    for i, c in enumerate(CLASSES):
        assert m[f"recall_{c}"] == pytest.approx(rec[i])


def test_metrics_majority_baseline():
    y = np.array([5] * 90 + [4] * 10)
    m = compute_metrics(y, np.full(100, 5))
    assert m["accuracy"] == 0.9 and m["balanced_acc"] == pytest.approx(0.5) and m["recall_mel"] == 0.0


def test_load_metadata_without_extension(tmp_path):
    (tmp_path / "part_1").mkdir()
    (tmp_path / "part_1" / "ISIC_1.jpg").write_bytes(b"x")
    (tmp_path / "HAM10000_metadata").write_text("lesion_id,image_id,dx\nHAM_1,ISIC_1,nv\n")
    out = load_metadata(tmp_path)
    assert out.loc[0, "path"].endswith("ISIC_1.jpg") and out.loc[0, "label"] == CLASSES.index("nv")
