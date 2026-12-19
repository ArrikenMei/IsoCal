"""Training-free retrieval from frozen gait embeddings."""

from .gallery import Gallery, encode_anchors, probe_window
from .matcher import METHODS, score

__all__ = ['Gallery', 'encode_anchors', 'probe_window', 'METHODS', 'score']
