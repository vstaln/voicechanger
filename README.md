# voicechanger

A live voice changer. The laptop records the microphone, encodes it with Opus at 32 kbit/s and streams it over SSH to a GPU machine, which converts it with CosyVoice 3 or an RVC model and streams the audio back. The client plays the result into a PulseAudio virtual microphone called `VoiceChanger_Mic`, so Discord, OBS or a browser can use it like any other input.

## Files

- `live.py` is the laptop client. It creates the virtual microphone, starts the server over SSH and keeps a short playback cushion, dropping audio when lag builds up.
- `cv3_live.py` is the CosyVoice 3 server. It runs the speech tokenizer, the flow-matching model and the HiFT vocoder in chunks with a small lookahead.
- `rvc_live.py` is the RVC server, built on [Applio](https://github.com/IAHispano/Applio).
- `discord_live_vc.py` needs no GPU. It shifts pitch and formants locally with Praat's PSOLA.
- `eval/` holds the scoring script and its results.
- `kaggle/rvc_narrator_train.py` is the Kaggle job that trained the [RVC narrator model](https://huggingface.co/vstalingrady/rvc-narrator).
- `model.py`, `train.py`, `train_encoder.py`, `prep.py`, `fetch_data.py`, `f0.py` and `kaggle/build.py` are an unfinished low-latency path: a causal content encoder distilled from HuBERT units, with RMVPE pitch, feeding a causal generator initialised from Vocos.
- `bench.py`, `bench_voc.py` and `bench_vocos.py` time encoder and vocoder candidates on CPU.

## Running it

The client reaches the GPU machine through an SSH host alias called `maid`. On that machine, CosyVoice 3 is checked out at `~/vc/cosyvoice3/repo` with its weights in `~/vc/cosyvoice3/model`, Applio lives at `~/vc/rvc/applio`, and each has its own `.venv`. Copy `cv3_live.py` to `~/vc/cosyvoice3/` and `rvc_live.py` to `~/vc/rvc/`. The laptop needs PulseAudio or PipeWire (`pactl`, `parec`, `pacat`) and ffmpeg built with libopus.

CosyVoice 3 copies the voice of a short reference clip. `cv3_live.py` reads it from `~/vc/seedvc/in/ref/hifi-tts_92/scarletletter_10_hawthorne_0419.wav`, so put your target clip there or change the `--ref` default. For RVC, download `narrator_200e_26200s.pth` and `narrator.index` from the [model page](https://huggingface.co/vstalingrady/rvc-narrator) into `~/vc/rvc/models/` on the GPU machine.

```
python live.py
python live.py --engine rvc --model ~/vc/rvc/models/narrator_200e_26200s.pth --index ~/vc/rvc/models/narrator.index
python discord_live_vc.py
```

## Results

Six clips from four male Hi-Fi TTS speakers were converted to one female target voice (Hi-Fi TTS speaker 92). Similarity is the cosine similarity of CAM++ speaker embeddings. Word error rate compares Whisper's transcript of the output with its transcript of the source clip. Rows marked with two clips are too small to compare closely.

| System | Clips | Median F0 (Hz) | Similarity to target | Similarity to source | WER |
|---|---|---|---|---|---|
| Source | 6 | 125.9 | 0.353 | 1.000 | 0.000 |
| LLVC | 6 | 236.4 | 0.442 | 0.267 | 0.051 |
| MeanVC 2, 120 ms | 6 | 214.1 | 0.814 | 0.309 | 0.076 |
| MeanVC 2, 40 ms | 2 | 208.9 | 0.792 | 0.231 | 0.029 |
| StreamVoiceAnon, offline | 6 | 213.7 | 0.484 | 0.267 | 0.076 |
| StreamVoiceAnon, streaming | 2 | 216.4 | 0.439 | 0.228 | 0.130 |
| CosyVoice 3, offline | 6 | 214.7 | 0.808 | 0.306 | 0.024 |
| CosyVoice 3, streaming | 6 | 215.1 | 0.806 | 0.299 | 0.024 |
| PSOLA | 6 | 207.8 | 0.487 | 0.445 | 0.009 |

Streaming CosyVoice 3 kept its offline quality, which is why the live client uses it. The `scores_live*.csv` and `scores_abl.csv` files hold ablations of the live path, including whole-clip versus windowed vocoding.

## License

The code is MIT. CosyVoice 3, Applio and every model they load keep their own licenses.
