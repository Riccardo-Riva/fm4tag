"""Class weights from the class-dict file (use_class_weights=true): read at startup, every wrong setup fails with a
message that names the fix.  Each test builds its own small config."""

from __future__ import annotations

import pytest
import yaml
from omegaconf import OmegaConf

from fm4tag.runner.run import class_weights_from_config


def _cfg(class_dict_path, n_classes=3):
    return OmegaConf.create(
        {
            'class_dict_path': None
            if class_dict_path is None
            else str(class_dict_path),
            'global_object': 'jets',
            'variables': {
                'jets': {'label': 'flavour', 'unique_labels': list(range(n_classes))}
            },
        }
    )


def _write(tmp_path, content):
    path = tmp_path / 'class_dict.yaml'
    path.write_text(yaml.safe_dump(content))
    return path


def test_reads_the_weights_of_the_global_label(tmp_path):
    path = _write(
        tmp_path,
        {'jets': {'flavour': [1.5, 1.0, 4.0], 'other': [9, 9]}, 'tracks': {'x': [1]}},
    )
    assert class_weights_from_config(_cfg(path)) == [1.5, 1.0, 4.0]


def test_null_path_raises():
    with pytest.raises(
        ValueError, match='needs class_dict_path.*use_class_weights=false'
    ):
        class_weights_from_config(_cfg(None))


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match='missing.yaml.*does not exist'):
        class_weights_from_config(_cfg(tmp_path / 'missing.yaml'))


@pytest.mark.parametrize(
    'content,found',
    [
        ({'tracks': {'flavour': [1, 1, 1]}}, r"top-level keys \['tracks'\]"),
        ({'jets': {'pt_bin': [1, 1, 1]}}, r"jets keys \['pt_bin'\]"),
        ({}, r'top-level keys \[\]'),
    ],
)
def test_missing_entry_raises_and_lists_what_is_there(tmp_path, content, found):
    path = _write(tmp_path, content)
    with pytest.raises(
        ValueError, match=rf'no class weights for jets\.flavour \(found {found}\)'
    ):
        class_weights_from_config(_cfg(path))


def test_wrong_number_of_weights_raises(tmp_path):
    path = _write(tmp_path, {'jets': {'flavour': [1.0, 2.0]}})
    with pytest.raises(
        ValueError, match=r'2 class weights for jets\.flavour, but 3 classes'
    ):
        class_weights_from_config(_cfg(path))
