from collections import Counter

from src.constants import NUM_TRAIN, weather_of
from src.data.split import make_folds, make_groups, make_lowo_folds


def test_folds_partition_all_images():
    folds = make_folds()
    vals = [set(v) for _, v in folds]
    assert sum(len(v) for v in vals) == NUM_TRAIN
    assert set().union(*vals) == set(range(NUM_TRAIN))
    for train, val in folds:
        assert not set(train) & set(val)
        assert len(train) + len(val) == NUM_TRAIN


def test_folds_weather_balanced():
    for _, val in make_folds():
        assert Counter(weather_of(i) for i in val) == {"Normal": 200, "Rain": 200, "Snow": 200, "Fallen": 200}


def test_groups_never_split():
    for train, val in make_folds():
        val_set = set(val)
        for g in make_groups(50):
            inside = sum(i in val_set for i in g)
            assert inside in (0, len(g))


def test_deterministic_and_seed_dependent():
    assert make_folds(seed=42) == make_folds(seed=42)
    assert make_folds(seed=42)[0][1] != make_folds(seed=7)[0][1]


def test_lowo():
    folds = make_lowo_folds()
    assert [w for w, _, _ in folds] == ["Normal", "Rain", "Snow", "Fallen"]
    for w, train, val in folds:
        assert len(val) == 1000 and all(weather_of(i) == w for i in val)
        assert len(train) == 3000


def test_training_seed_does_not_change_folds():
    from src.config import load_config
    from src.data.split import get_fold
    a = load_config("configs/e06_unet_r34_30ep.yaml")
    b = load_config("configs/e06_unet_r34_30ep.yaml", ["seed=7"])
    assert get_fold(a, 0) == get_fold(b, 0)
