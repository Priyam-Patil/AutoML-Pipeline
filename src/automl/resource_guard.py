"""One bounded training slot for the local demonstration process."""

from contextlib import contextmanager
from threading import BoundedSemaphore


_training_slot = BoundedSemaphore(1)


class TrainingBusyError(RuntimeError):
    pass


@contextmanager
def training_slot():
    if not _training_slot.acquire(blocking=False):
        raise TrainingBusyError("Another training run is active. Please try again shortly.")
    try:
        yield
    finally:
        _training_slot.release()
