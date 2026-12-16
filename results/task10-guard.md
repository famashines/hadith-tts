# Task 10: the own lift of voice 1, validation texts

Result: pass.

171 ClArTTS validation texts, voice 1, tail 44 dB on both sides: the lift of voice 0 (8 dB) against the own lift. Whisper on cuda. Read one time.
The limits are in "Task 10" of the plan of version 0.2.

| Measure | Lift of voice 0 -> own lift | Result |
| --- | --- | --- |
| UTMOS | 2.689 -> 2.689, +0.000 ± 0.002 | pass |
| Doubtful `s ʃ f θ` | 2.46% -> 2.70% of 407, 1 worse, 0 better, p=1 | pass |
| Doubtful `x ħ sˤ` | 9.50% -> 9.50% of 200, 0 worse, 0 better, p=1 | pass |
| Doubtful vowels | 0.30% -> 0.35% of 3683, 2 worse, 0 better, p=0.5 | pass |
| WER, no timestamps | 3.50% -> 3.43%, -0.07 ± 0.14 points | pass |
| WER, timestamps, 300 ms lead | 3.64% -> 3.64%, +0.00 ± 0.19 points | pass |
| CER, no timestamps | 0.79% -> 0.78%, -0.01 ± 0.03 points | pass |
| CER, timestamps, 300 ms lead | 0.78% -> 0.78%, +0.00 ± 0.04 points | pass |

- Model: `899c48d01103`. Date: 2026-12-16.
