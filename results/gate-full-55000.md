# Gates: full-55000 against the baseline

The 171 ClArTTS validation clips, paired with `results/gate-baseline.json`. `better`: better at 95%.

| Gate | new minus baseline, or baseline -> new | result |
| --- | --- | --- |
| 1. UTMOS (fail: whole interval below -0.03) | +0.214 ± 0.022 | pass, better |
| 2. Aligner `s` | 0.0% -> 0.0%, 0 worse, 0 better, p=1 | pass |
| 2. Aligner `ʃ` | 16.3% -> 16.3%, 0 worse, 0 better, p=1 | pass |
| 2. Aligner `f` | 0.0% -> 0.0%, 0 worse, 0 better, p=1 | pass |
| 2. Aligner `θ` | 21.7% -> 21.7%, 2 worse, 2 better, p=1 | pass |
| 2. Aligner `s ʃ f θ` | 3.2% -> 3.2%, 2 worse, 2 better, p=1 | pass |
| 3. Doubtful vowels | 1.79% -> 1.74%, 13 worse, 15 better, p=0.851 | pass |
| 4. Target: pauses below speech, dB (interval above 0) | +8.23 ± 0.79 | reached |

No-harm gates failed: none. Pause floor target: reached.
Target 5 (band condition of ʃ f θ) is measured by the band check (`bands.py`). The new state replaces the
baseline only if no gate fails and target 4 or 5 is reached.

Extra rule for states trained with the pulse mute, set after the baseline was frozen:
no increase of the doubtful share at 95%.

| Extra rule | baseline -> new | result |
| --- | --- | --- |
| Aligner `x ħ sˤ` | 8.0% -> 10.5% (200), 8 worse, 3 better, p=0.227 | pass |
| Aligner `sˤ` | 0.0% -> 0.0% (58), 0 worse, 0 better, p=1 | pass |

| Reported, no gate | new minus baseline |
| --- | ---: |
| DNSMOS SIG | -0.016 ± 0.017 |
| DNSMOS BAK | +0.051 ± 0.012 |
| DNSMOS OVRL | +0.020 ± 0.018 |
| CPP vowels, dB | -1.332 ± 0.078 |

WER and CER: `uv run eval.py --split validation --onnx model.onnx --name NAME --device cuda`.

- Date: 2026-12-13. Command: `uv run gate.py full-55000=model.onnx`. CPU, 2 threads.
- Model SHA-256: `bf8931669c65415ee928b8d24bd380d85adbc888d886a51b64eadf430608a79a`.
