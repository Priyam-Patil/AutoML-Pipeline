import os
import time
import uuid

import pytest

from automl.resource_guard import TrainingBusyError, training_slot
from automl.session_storage import cleanup_old_sessions, touch_session
import automl.session_storage as session_storage


def test_training_guard_releases_after_error():
    with pytest.raises(ValueError):
        with training_slot():
            with pytest.raises(TrainingBusyError):
                with training_slot():
                    pass
            raise ValueError("failed run")
    with training_slot():
        pass


def test_session_cleanup_preserves_active_and_recent(tmp_path):
    active, recent, stale = [uuid.uuid4().hex for _ in range(3)]
    for name in (active, recent, stale):
        touch_session(tmp_path, name)
    old = time.time() - 40 * 86400
    os.utime(tmp_path / stale / "last_used", (old, old))
    os.utime(tmp_path / active / "last_used", (old, old))
    session_storage._active_sessions.discard(stale)
    assert cleanup_old_sessions(tmp_path, active) == 1
    assert (tmp_path / active).exists()
    assert (tmp_path / recent).exists()
    assert not (tmp_path / stale).exists()


def test_cleanup_keeps_other_active_session_even_with_old_marker(tmp_path):
    current, other = uuid.uuid4().hex, uuid.uuid4().hex
    touch_session(tmp_path, current)
    touch_session(tmp_path, other)
    old = time.time() - 40 * 86400
    os.utime(tmp_path / other / "last_used", (old, old))
    assert cleanup_old_sessions(tmp_path, current) == 0
    assert (tmp_path / other).exists()
