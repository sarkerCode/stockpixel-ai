"""ONNX Runtime CPU inference session wrapper."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import onnxruntime as ort

from stockpixel.config import NUM_THREADS
from stockpixel.utils.logger import logger


class OnnxEngine:
    """Manages an ONNX Runtime inference session strictly using CPU execution."""

    def __init__(self, model_path: Path, num_threads: int = NUM_THREADS):
        """Initializes the ONNX runtime CPU engine.

        Args:
            model_path: Path to the .onnx model file.
            num_threads: Number of CPU threads to allocate for parallel operators.
        """
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {self.model_path}")

        self.num_threads = max(1, num_threads)
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: str = ""
        self.output_name: str = ""

        self._load_session()

    def _load_session(self):
        """Loads and configures the ONNX runtime CPU session."""
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # Strictly enforce CPU execution provider
        providers = ["CPUExecutionProvider"]

        try:
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=opts, providers=providers
            )
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            logger.info(
                f"Loaded ONNX model '{self.model_path.name}' with {self.num_threads} CPU threads."
            )
        except Exception as e:
            logger.error(f"Failed to load ONNX model {self.model_path}: {e}")
            raise RuntimeError(f"Unable to initialize ONNX session: {e}") from e

    def run(self, input_tensor: np.ndarray) -> np.ndarray:
        """Executes inference on the CPU.

        Args:
            input_tensor: NCHW float32 NumPy array.

        Returns:
            np.ndarray: Output tensor from the neural network.
        """
        if self.session is None:
            raise RuntimeError("InferenceSession is not active.")

        outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
        return outputs[0]

    def close(self):
        """Explicitly unloads the inference session to free memory."""
        self.session = None
