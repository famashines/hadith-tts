# Gate baseline

`step-45000` on the 171 ClArTTS validation clips. Per-clip and per-position values: `results/gate-baseline.json`.

| Measure | mean ± 95% interval |
| --- | ---: |
| UTMOS naturalness | 2.287 ± 0.042 |
| Pauses below speech, dB | 45.938 ± 0.973 |
| DNSMOS SIG | 3.425 ± 0.018 |
| DNSMOS BAK | 4.079 ± 0.013 |
| DNSMOS OVRL | 3.172 ± 0.021 |
| CPP vowels, dB | 24.695 ± 0.123 |

| Doubtful for the aligner | share | positions |
| --- | ---: | ---: |
| `s` | 0.00% | 157 |
| `ʃ` | 16.33% | 49 |
| `f` | 0.00% | 178 |
| `θ` | 21.74% | 23 |
| `s ʃ f θ` | 3.19% | 407 |
| vowels (margin under -1.0) | 1.79% | 3683 |

- Date: 2026-12-13. Command: `uv run gate.py --freeze step-45000=model.onnx`. CPU, 2 threads.
- Model SHA-256: `05b71bd3329e9d508224f35e1cfac6bd41c06c3beba3411232246ec9830245f8`.
