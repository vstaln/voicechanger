import sys, time, numpy as np, onnxruntime as ort
so = ort.SessionOptions(); so.intra_op_num_threads = 4
for name in ["hubert_model_quantized.onnx", "hubert_model.onnx"]:
    s = ort.InferenceSession("models/" + name, so, providers=["CPUExecutionProvider"])
    inp = s.get_inputs()[0].name
    for ms in (200, 400, 800):
        x = np.random.randn(1, 16 * ms).astype(np.float32)
        s.run(None, {inp: x})
        t = []
        for _ in range(8):
            a = time.perf_counter(); s.run(None, {inp: x}); t.append((time.perf_counter() - a) * 1000)
        print(f"{name} audio={ms}ms median={np.median(t):.0f}ms rtf={np.median(t)/ms:.2f}", flush=True)
