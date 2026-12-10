from . import classical, foundation  # noqa: F401  (register in-process backends)
from .base import ForecastBackend, find_backend, get_backend, list_backends, register
from .remote import RemoteBackend, register_from_env

register_from_env()  # model workers from MAT_WORKERS replace in-process backends of the same name

__all__ = ["ForecastBackend", "RemoteBackend", "find_backend", "get_backend", "list_backends", "register"]
