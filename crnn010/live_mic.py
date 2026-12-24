"""Listen to a microphone (or replay a file) and flag gunshots.

    python live_mic.py --list                     # capture devices
    python live_mic.py --check                    # level, noise floor, clipping
    python live_mic.py --record 10 clip.wav       # save a test recording
    python live_mic.py                            # live, newest crnn010 run
    python live_mic.py --model 04                 # live, old CRNN-PCEN
    python live_mic.py --file clip.wav            # same pipeline on a file

Capture uses ALSA's `arecord`, so no PortAudio is needed on Linux or Raspberry
Pi. Detections (audio + JSON line) are saved to outputs/detections/.
"""

from __future__ import annotations

import argparse
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

import features as F

DETECTIONS = Path(__file__).resolve().parent / "outputs" / "detections"
MIC_SR = 48000
CLIP_LEVEL = 0.99


def dbfs(x: float) -> float:
    return 20 * np.log10(max(x, 1e-6))


class MicError(RuntimeError):
    pass


def mic_chunks(device: str, seconds: float, sr: int = MIC_SR):
    """Yield consecutive mono float32 chunks of `seconds` until closed."""
    if not shutil.which("arecord"):
        raise MicError("`arecord` not found. Install it with: sudo apt install alsa-utils")
    size = int(sr * seconds) * 2
    proc = subprocess.Popen(
        ["arecord", "-q", "-D", device, "-f", "S16_LE", "-r", str(sr), "-c", "1", "-t", "raw"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                proc.terminate()
                reason = proc.stderr.read().decode(errors="replace").strip()
                raise MicError(f"Microphone '{device}' stopped: {reason or 'no audio received'}")
            yield np.frombuffer(buf, "<i2").astype(np.float32) / 32768
    finally:
        proc.terminate()
        proc.wait()


class Stream:
    """Turns consecutive hops of audio into windows, scores and merged events."""

    def __init__(self, detector, threshold: float, min_dbfs: float = -60.0, cooldown: float = 1.0):
        self.det, self.threshold = detector, threshold
        self.min_peak = 10 ** (min_dbfs / 20)
        self.cooldown = cooldown
        self.buf = np.zeros(F.WIN, np.float32)
        self.t = 0.0
        self.last_hit = -1e9

    def push(self, hop: np.ndarray) -> dict:
        self.buf = np.concatenate([self.buf, hop])[-F.WIN:]
        self.t += len(hop) / F.SR
        peak = float(np.max(np.abs(self.buf)))
        prob = float(self.det.score(self.buf[None])[0]) if peak >= self.min_peak else 0.0
        hit = prob >= self.threshold
        new = hit and self.t - self.last_hit >= self.cooldown
        if hit:
            self.last_hit = self.t
        return dict(t=round(self.t, 2), prob=prob, peak_dbfs=round(dbfs(peak), 1),
                    clipped=peak >= CLIP_LEVEL, event=new)


def save_event(r: dict, audio: np.ndarray, model: str) -> Path:
    DETECTIONS.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    path = DETECTIONS / f"{now:%Y%m%d_%H%M%S_%f}.wav"
    sf.write(path, audio, F.SR)
    with open(DETECTIONS / "events.jsonl", "a") as f:
        f.write(json.dumps({"time": now.isoformat(), "model": model, "file": path.name, **r}) + "\n")
    return path


def describe(r: dict) -> str:
    return (f"t={r['t']:.2f}s prob={r['prob']:.3f} peak={r['peak_dbfs']:.1f} dBFS"
            + (" CLIPPED" if r["clipped"] else ""))


def run_file(stream: Stream, path: Path) -> list[dict]:
    y = F.load_audio(path)
    y = np.pad(y, (0, F.WIN))  # let the last sound pass through the whole window
    results = [stream.push(y[i:i + F.HOP]) for i in range(0, len(y) - F.HOP + 1, F.HOP)]
    events = [r for r in results if r["event"]]
    for r in events:
        print("GUNSHOT " + describe(r))
    print(f"{path.name}: {len(events)} event(s), highest prob {max(r['prob'] for r in results):.3f}, "
          f"threshold {stream.threshold:.3f}")
    return results


def run_live(stream: Stream, device: str, duration: float | None, save: bool) -> None:
    """Capture on its own thread so slow inference never drops samples silently."""
    q: queue.Queue = queue.Queue(maxsize=20)
    stop = threading.Event()

    def capture():
        try:
            for chunk in mic_chunks(device, F.HOP / F.SR):
                if stop.is_set():
                    return
                try:
                    q.put_nowait(chunk)
                except queue.Full:
                    q.put(MicError("Inference is slower than real time on this machine."))
                    return
        except Exception as e:  # handed to the main thread, which raises it
            q.put(e)

    stream.det.score(np.zeros((1, F.WIN), np.float32))  # build the graph before audio arrives
    thread = threading.Thread(target=capture, daemon=True)
    thread.start()
    print(f"Listening on '{device}' with {stream.det.name}, threshold {stream.threshold:.3f}. Ctrl+C stops.")
    busy, count, events = 0.0, 0, 0
    try:
        while duration is None or stream.t < duration:
            item = q.get(timeout=10)
            if isinstance(item, Exception):
                raise item
            t0 = time.perf_counter()
            r = stream.push(F.resample(item, MIC_SR))
            busy += time.perf_counter() - t0
            count += 1
            if r["event"]:
                events += 1
                where = f" -> {save_event(r, stream.buf, stream.det.name).name}" if save else ""
                print("\rGUNSHOT " + describe(r) + where)
            elif sys.stdout.isatty():
                print("\r" + describe(r) + "    ", end="", flush=True)
    except queue.Empty:
        raise MicError(f"No audio from '{device}' for 10 seconds.") from None
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        thread.join(timeout=2)
    if count:
        print(f"\n{stream.t:.1f}s heard, {events} event(s), {1000 * busy / count:.0f} ms per 250 ms hop")


def record(device: str, seconds: float) -> np.ndarray:
    chunks = mic_chunks(device, 0.25)
    try:
        return np.concatenate([next(chunks) for _ in range(max(1, round(seconds / 0.25)))])
    finally:
        chunks.close()


def check(device: str) -> None:
    print("Measuring 3 seconds; nothing is saved...")
    y = record(device, 3.5)[MIC_SR // 2:]  # skip the start-up transient
    levels = [np.sqrt(np.mean(c ** 2)) for c in np.array_split(y - y.mean(), 60)]
    peak = float(np.max(np.abs(y)))
    print(f"noise floor {dbfs(np.percentile(levels, 10)):6.1f} dBFS\n"
          f"peak        {dbfs(peak):6.1f} dBFS\n"
          f"DC offset   {y.mean():+.4f}\n"
          f"clipped     {np.mean(np.abs(y) >= CLIP_LEVEL):.3%} of samples")
    if peak < 1e-4:
        print("PROBLEM: silence. The microphone is muted or this is the wrong device.")
    elif peak >= CLIP_LEVEL:
        print("PROBLEM: clipping. Lower the capture gain.")
    else:
        print("Microphone is delivering audio.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--record", nargs=2, metavar=("SECONDS", "OUT.wav"))
    mode.add_argument("--file", type=Path)
    ap.add_argument("--device", default="default", help="ALSA device, see --list")
    ap.add_argument("--model", default="latest", help="latest, 04, or a run directory")
    ap.add_argument("--threshold", type=float, help="default: the threshold chosen on validation data")
    ap.add_argument("--min-dbfs", type=float, default=-60.0, help="ignore windows quieter than this")
    ap.add_argument("--duration", type=float, help="stop after this many seconds")
    ap.add_argument("--no-save", action="store_true", help="do not save detection audio")
    args = ap.parse_args()
    if args.list:
        print("default\n" + subprocess.run(["arecord", "-l"], capture_output=True, text=True).stdout
              + "Use a card/device pair as plughw:CARD,DEVICE")
    elif args.check:
        check(args.device)
    elif args.record:
        out = Path(args.record[1])
        if out.exists():
            raise SystemExit(f"{out} already exists; choose another name.")
        sf.write(out, record(args.device, float(args.record[0])), MIC_SR, subtype="PCM_16")
        print(f"Saved {out}")
    else:
        from detector import Detector

        det = Detector(args.model)
        stream = Stream(det, det.threshold if args.threshold is None else args.threshold, args.min_dbfs)
        if args.file:
            run_file(stream, args.file)
        else:
            run_live(stream, args.device, args.duration, not args.no_save)


if __name__ == "__main__":
    try:
        main()
    except (MicError, FileNotFoundError) as e:
        raise SystemExit(f"Error: {e}")
