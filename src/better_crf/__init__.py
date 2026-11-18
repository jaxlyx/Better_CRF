"""Portable C. elegans head-neuron identity inference."""
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from .api import Config, Model, annotate, default_config, start_editor
from .data import Query, default_resource_folder, load_query, save_query
from .workflow import AnnotationRun, run_annotation

__version__ = "2.1.1"
__all__ = ["Config", "Model", "Query", "annotate", "default_config", "load_query",
           "save_query", "default_resource_folder", "start_editor", "AnnotationRun",
           "run_annotation"]
