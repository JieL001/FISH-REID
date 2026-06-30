"""Backend adapters for the industrial fish pipeline.

The default project remains self-contained, but these adapters define the
interfaces used by production CADL/CLIP-ReID and fish measurement models.
"""

from .measurement_backend import ExternalMeasurementJsonBackend, ProductionMeasurementBackend
from .reid_backend import CADLClipReIDBackend, PrototypeGalleryBackend

__all__ = [
    "CADLClipReIDBackend",
    "ExternalMeasurementJsonBackend",
    "ProductionMeasurementBackend",
    "PrototypeGalleryBackend",
]
