import csv
import hashlib
import json
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
import webrtcvad

ROOT = Path("inputs/speechocean762/WAVE")
weights = Path("inputs/encoder.onnx")
filters = np.load("inputs/mel_filters.npz")["mel_80"]
window = np.hanning(401)[:-1].astype("float32")
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.inter_op_num_threads = 1
session = ort.InferenceSession(str(weights), opts, providers=["CPUExecutionProvider"])

def encode(samples):
    signal = np.zeros(480000, dtype=np.float32)
    signal[:len(samples)] = samples
    centered = np.pad(signal, (200, 200), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(centered, 400)[::160][:-1]
    spec = np.abs(np.fft.rfft(frames * window, axis=1))**2
    mel = filters @ spec.T.astype(np.float32)
    logmel = np.log10(np.maximum(mel, 1e-10))
    features = (np.maximum(logmel, logmel.max()-8) + 4) / 4
    hidden = session.run(["last_hidden_state"], {"input_features": features[None]})[0][0]
    valid = (len(samples) + 319) // 320
    assert hidden.shape == (1500, 512)
    return hidden[:valid].mean(axis=0), valid, hidden

def cropped(path):
    with wave.open(str(path)) as f:
        assert (f.getframerate(),f.getnchannels(),f.getsampwidth()) == (16000,1,2)
        raw = f.readframes(f.getnframes())
    if len(raw) > 30*32000:
        raise ValueError("over_30s")
    vad = webrtcvad.Vad(2)
    flags = [vad.is_speech(raw[i:i+640],16000) for i in range(0,len(raw)-639,640)]
    if not any(flags):
        raise ValueError("no_speech")
    start, end = flags.index(True), len(flags)-flags[::-1].index(True)
    return np.frombuffer(raw[start*640:end*640],dtype="<i2").astype("float32")/32768,start,end

if __name__ == "__main__":
    checks = []
    for sec in [1,10]:
        sine = .1*np.sin(2*np.pi*220*np.arange(16000*sec)/16000).astype("float32")
        vector, n, h = encode(sine)
        reference = np.average(h,axis=0,weights=(np.arange(1500)<50*sec))
        assert n==50*sec and np.allclose(vector,reference,atol=1e-5)
        checks.append(dict(seconds=sec,valid=n,excluded=1500-n,max_diff=float(np.max(np.abs(vector-reference)))))
    print("checks", checks, flush=True)
    speakers = dict(line.split() for line in Path("inputs/meta/train/utt2spk").read_text().splitlines())
    rows, vectors, ids = [], [], []
    start_time = time.perf_counter()
    for uid in sorted(speakers)[:100]:
        spk = speakers[uid]
        row = dict(id=uid,speaker=spk)
        begin = time.perf_counter()
        try:
            audio, first, end = cropped(ROOT/f"SPEAKER{spk}"/f"{uid}.WAV")
            vector, n, _ = encode(audio)
            assert n==end-first and np.isfinite(vector).all()
            rows.append(dict(**row,first_sec=first/50,end_sec=end/50,valid_frames=n,seconds=time.perf_counter()-begin,status="ok"))
            ids.append(uid)
            vectors.append(vector)
        except ValueError as error:
            rows.append(dict(**row,status=str(error)))
        if len(rows)%20==0: print(len(rows),round(time.perf_counter()-start_time,1),flush=True)
    elapsed = time.perf_counter()-start_time
    with open("results/benchmark.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["id","speaker","first_sec","end_sec","valid_frames","seconds","status"])
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed("results/vectors.npz",ids=ids,B=np.stack(vectors))
    summary=dict(model="Xenova/whisper-base/onnx/encoder_model.onnx",sha256=hashlib.file_digest(weights.open("rb"),"sha256").hexdigest(),mel_sha256=hashlib.sha256(Path("inputs/mel_filters.npz").read_bytes()).hexdigest(),runtime=ort.__version__,numpy=np.__version__,vad=webrtcvad.__version__,provider="CPUExecutionProvider",threads=4,selection="first 100 sorted official training utterance IDs",test_labels_opened=False,warmup=checks,attempted=len(rows),valid=len(ids),speakers=len({r["speaker"] for r in rows}),elapsed_seconds=elapsed,projected_5000_minutes=elapsed*50/60)
    Path("results/benchmark.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)
