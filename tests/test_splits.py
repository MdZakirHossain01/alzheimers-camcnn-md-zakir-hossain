import numpy as np
import pytest

from alzheimers_camcnn.splits import assert_disjoint, grouped_fold, random_image_split


def test_grouped_folds_keep_groups_together_and_cover_all_images():
    labels = np.repeat(np.arange(4), 100)
    groups = np.arange(400) // 4
    tests = []
    for fold in range(5):
        split = grouped_fold(labels, groups, fold)
        assert_disjoint(split, groups)
        assert sum(map(len, split.values())) == 400
        tests.append(split["test"])
    assert np.array_equal(np.sort(np.concatenate(tests)), np.arange(400))


def test_class_with_two_groups_is_in_train_and_test_but_not_val():
    labels = np.repeat([0, 1], [100, 20])
    groups = np.concatenate([np.arange(100) // 5, 100 + np.arange(20) // 10])
    for fold in range(5):
        split = grouped_fold(labels, groups, fold)
        assert_disjoint(split, groups)
        assert (labels[split["train"]] == 1).sum() == 10
        assert (labels[split["test"]] == 1).sum() == 10
        assert (labels[split["val"]] == 1).sum() == 0
    with pytest.raises(ValueError):
        grouped_fold(np.zeros(10), np.zeros(10), 0)


def test_random_split_is_stratified_and_disjoint():
    labels = np.repeat(np.arange(4), 50)
    split = random_image_split(labels)
    assert_disjoint(split)
    assert np.bincount(labels[split["test"]]).tolist() == [5, 5, 5, 5]


def test_overlap_is_detected():
    with pytest.raises(AssertionError):
        assert_disjoint({"train": np.array([0, 1]), "test": np.array([1])})
    with pytest.raises(AssertionError):
        assert_disjoint({"train": np.array([0]), "test": np.array([1])}, np.array([7, 7]))


def test_bad_fold_number():
    with pytest.raises(ValueError):
        grouped_fold(np.zeros(10), np.arange(10), 5)


def test_augmentation_applies_to_training_batches_only(aug_cfg):
    import torch

    from alzheimers_camcnn.transforms import prepare

    batch = torch.randint(0, 255, (3, 32, 32), dtype=torch.uint8)
    assert torch.equal(prepare(batch), prepare(batch))
    assert not torch.equal(prepare(batch, aug_cfg), prepare(batch))
    assert prepare(batch, aug_cfg).shape == (3, 3, 32, 32)
