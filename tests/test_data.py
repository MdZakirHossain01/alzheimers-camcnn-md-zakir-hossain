import numpy as np
import pytest

from alzheimers_camcnn.data import (
    index_folder,
    load_arrays,
    near_duplicate_groups,
    signatures,
)


def test_class_mapping_is_deterministic(image_root, class_dirs):
    first, _ = index_folder(image_root, class_dirs)
    second, _ = index_folder(image_root, class_dirs)
    assert first.equals(second)
    assert dict(zip(first.class_name, first.class_index)) == {
        name: k for k, name in enumerate(class_dirs)}
    assert (first.patient_id == "").all()


def test_unreadable_and_non_image_files_are_reported(image_root, class_dirs):
    (image_root / "NonDemented" / "broken.png").write_bytes(b"not a png")
    (image_root / "NonDemented" / "notes.txt").write_text("x")
    index, excluded = index_folder(image_root, class_dirs)
    assert len(index) == 40
    assert sorted(excluded.reason.str.split(":").str[0]) == ["not an image file", "unreadable"]


def test_missing_class_folder_raises(image_root, class_dirs):
    with pytest.raises(FileNotFoundError):
        index_folder(image_root, [*class_dirs, "Unknown"])


def test_exact_and_near_duplicates(image_root, class_dirs):
    source = image_root / "NonDemented" / "0.png"
    (image_root / "NonDemented" / "copy.png").write_bytes(source.read_bytes())
    index, _ = index_folder(image_root, class_dirs)
    assert index.sha256.duplicated().sum() == 1
    images = load_arrays(index, (32, 32))
    brighter = np.clip(images[0].astype(int) + 5, 0, 255).astype(np.uint8)
    noise = np.random.default_rng(1).integers(0, 255, (32, 32), dtype=np.uint8)
    groups = near_duplicate_groups(signatures(np.stack([images[0], brighter, noise])), 0.98)
    assert groups[0] == groups[1] != groups[2]
