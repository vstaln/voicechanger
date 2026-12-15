import argparse, fcntl, shlex, subprocess, sys, threading, time
from array import array

DECODE = "ffmpeg -nostdin -loglevel error -probesize 32 -analyzeduration 0 -fflags nobuffer -f ogg -i pipe:0 -f s16le -ar 16000 -ac 1 pipe:1"
ENCODE = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "pipe:0", "-c:a", "libopus", "-b:a", "32k", "-application", "voip", "-frame_duration", "20", "-flush_packets", "1", "-page_duration", "20000", "-f", "ogg", "pipe:1"]
SERVER = DECODE + " | exec systemd-run --user --pipe --quiet --collect --slice=erdos.slice -p MemoryMax=8G ~/vc/cosyvoice3/.venv/bin/python -u ~/vc/cosyvoice3/cv3_live.py --serve"
RVC_SERVER = DECODE.replace("-ar 16000", "-ar 48000") + " | exec systemd-run --user --pipe --quiet --collect --slice=erdos.slice -p MemoryMax=8G ~/vc/rvc/applio/.venv/bin/python -u ~/vc/rvc/rvc_live.py --serve"
FRAME = 960


def ensure_devices():
    sinks = subprocess.run(["pactl", "list", "short", "sinks"], capture_output=True, text=True).stdout
    if "vc_out" not in sinks:
        subprocess.run(["pactl", "load-module", "module-null-sink", "sink_name=vc_out", "sink_properties=device.description=VoiceChanger_Out"], check=True, capture_output=True)
        subprocess.run(["pactl", "load-module", "module-remap-source", "master=vc_out.monitor", "source_name=vc_mic", "source_properties=device.description=VoiceChanger_Mic"], check=True, capture_output=True)


def main():
    p = argparse.ArgumentParser(description="Live CosyVoice 3 voice changer: laptop mic -> maid GPU -> VoiceChanger_Mic")
    p.add_argument("--speakers", action="store_true", help="play to the default output instead of the virtual mic")
    p.add_argument("--mic", help="PulseAudio source to record from (default: system default)")
    p.add_argument("--buffer", type=float, default=0.4, help="playback cushion in seconds")
    p.add_argument("--max-lag", type=float, default=2.2, help="drop audio once the cushion grows past this")
    p.add_argument("--engine", choices=["cv3", "rvc"], default="cv3", help="CosyVoice 3 or RVC on maid")
    p.add_argument("--model", help="RVC .pth path on maid (rvc only)")
    p.add_argument("--index", help="RVC .index path on maid (rvc only)")
    p.add_argument("--pitch", type=int, default=12, help="RVC pitch shift in semitones (rvc only)")
    a = p.parse_args()
    if a.engine == "rvc" and not a.model:
        p.error("--engine rvc needs --model")
    server, name = SERVER, "CosyVoice 3"
    if a.engine == "rvc":
        server, name = RVC_SERVER + f" --model {shlex.quote(a.model)} --pitch {a.pitch}" + (f" --index {shlex.quote(a.index)}" if a.index else ""), "RVC"
    ensure_devices()
    rec_cmd = ["parec", "--raw", "--format=s16le", "--rate=16000", "--channels=1", "--latency-msec=20"]
    if a.mic:
        rec_cmd.append(f"--device={a.mic}")
    srv = subprocess.Popen(["ssh", "-T", "-o", "Compression=no", "-o", "ServerAliveInterval=5", "maid", server], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f"[live] loading {name} on maid (about 30 s)...", file=sys.stderr, flush=True)
    for line in srv.stderr:
        if line.strip() == b"READY":
            break
    else:
        sys.exit("[live] server failed to start")

    def errors():
        for line in srv.stderr:
            t = line.decode(errors="replace").rstrip()
            if t.startswith(("dropped", "slow step", "Traceback")) or "Error" in t:
                print(f"[maid] {t}", file=sys.stderr, flush=True)

    threading.Thread(target=errors, daemon=True).start()
    mic = subprocess.Popen(rec_cmd, stdout=subprocess.PIPE)
    rec = subprocess.Popen(ENCODE, stdin=mic.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def pump():
        try:
            while b := rec.stdout.read1(4096):
                srv.stdin.write(b)
                srv.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass
        srv.stdin.close()

    threading.Thread(target=pump, daemon=True).start()
    dev = "@DEFAULT_SINK@" if a.speakers else "vc_out"
    play = subprocess.Popen(["pacat", "--raw", "--playback", "--format=s16le", "--rate=24000", "--channels=1", "--latency-msec=60", f"--device={dev}"], stdin=subprocess.PIPE)
    fcntl.fcntl(play.stdin.fileno(), fcntl.F_SETPIPE_SZ, 4096)
    buf, lock = bytearray(), threading.Lock()
    cushion, cap = int(a.buffer * 24000) * 2, int(a.max_lag * 24000) * 2

    def reader():
        while b := srv.stdout.read1(65536):
            with lock:
                buf.extend(b)
                if len(buf) > cap:
                    drop = (len(buf) - cushion) // 2 * 2
                    del buf[:drop]
                    print(f"[live] network burst: skipped {drop / 48000:.2f}s", file=sys.stderr, flush=True)
        print("[live] server closed", file=sys.stderr, flush=True)

    threading.Thread(target=reader, daemon=True).start()
    print(f"[live] streaming to {'speakers' if a.speakers else 'VoiceChanger_Mic'}; Ctrl+C to stop", file=sys.stderr, flush=True)
    primed = False
    silence = bytes(FRAME * 2)
    try:
        while srv.poll() is None:
            with lock:
                if not primed and len(buf) >= cushion:
                    primed = True
                if primed and len(buf) >= FRAME * 2:
                    chunk = bytes(buf[:FRAME * 2])
                    del buf[:FRAME * 2]
                    while len(buf) >= cushion + FRAME * 2 and max(map(abs, array("h", chunk))) < 500:
                        chunk = bytes(buf[:FRAME * 2])
                        del buf[:FRAME * 2]
                else:
                    chunk = None
                    if primed and not buf:
                        primed = False
            if chunk is None:
                play.stdin.write(silence)
            else:
                play.stdin.write(chunk)
            play.stdin.flush()
    except KeyboardInterrupt:
        pass
    finally:
        for x in (mic, rec, srv, play):
            x.terminate()


if __name__ == "__main__":
    main()
