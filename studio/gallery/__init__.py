"""Gallery — index outputs on disk + read/write metadata sidecars."""
from .gallery import Gallery, GalleryEntry, write_sidecar, read_sidecar

__all__ = ["Gallery", "GalleryEntry", "write_sidecar", "read_sidecar"]
