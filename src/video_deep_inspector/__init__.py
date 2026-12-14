"""Video Deep Inspector — Low-token multimodal video analysis CLI combining scene-cut pacing telemetry, timestamped single-image contact sheets, dominant HEX palettes, and offline faster-whisper transcripts."""

__version__ = "0.2.0"
from . import v2_extensions
__all__ = ['inspector', 'v2_extensions', '__version__']
