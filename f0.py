from pathlib import Path

import numpy as np
import onnxruntime as ort

MODEL_PATH = Path(__file__).resolve().parent / "models" / "rmvpe.onnx"
CENTS = 1997.3794084376191 + 20.0 * np.arange(360)
VOICING_THRESHOLD = 0.03


class F0Tracker:
    def __init__(self, threads=4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(MODEL_PATH), opts, providers=[p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, audio16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        audio = np.ascontiguousarray(audio16k, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("audio16k must be mono with shape (N,)")
        salience = self.session.run(None, {self.input_name: audio[None]})[0][0].astype(np.float64)
        peak = salience.argmax(axis=1)
        idx = np.clip(peak[:, None] + np.arange(-4, 5)[None, :], 0, salience.shape[1] - 1)
        weights = np.maximum(np.take_along_axis(salience, idx, axis=1), 0.0)
        cents = (weights * CENTS[idx]).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-12)
        voiced = salience.max(axis=1) > VOICING_THRESHOLD
        f0 = np.where(voiced, 10.0 * 2.0 ** (cents / 1200.0), 0.0).astype(np.float32)
        return f0, voiced
