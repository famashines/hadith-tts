# The last sound before a stop

The 203 ClArTTS test clips that the data step accepted. Mean ± 95% interval over the clips. The lift is for `b`, `d` or a voiceless
consonant but `s`, `ʃ`, `sˤ`, that the model follows with a pause of 4 frames or more (70 clips at the clip end, 47 before a pause in the clip).
The last three rows are for the last sound of the clip, of any class. Each case is `synth.py --lift-ends LIFT --stretch-ends X --tail DB`.

| Measure | reader | model, none | model, lift 8, x1, tail 0 | model, lift 8, x1.12, tail 0 | model, lift 8, x1.12, tail 44 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Last consonant at the clip end, dB against the speech of the clip | -19.13 ± 2.36 | -23.82 ± 1.76 | -21.73 ± 1.66 | -19.54 ± 1.66 | -18.79 ± 1.55 |
| Its second half, dB | -25.16 ± 2.34 | -33.05 ± 1.75 | -28.12 ± 1.72 | -26.70 ± 1.85 | -24.12 ± 1.55 |
| Last consonant before a pause in the clip, dB | -20.17 ± 2.76 | -26.08 ± 2.47 | -23.50 ± 2.30 | -21.68 ± 2.27 | -20.97 ± 2.15 |
| Its second half, dB | -24.24 ± 2.51 | -33.03 ± 2.20 | -28.07 ± 2.13 | -26.60 ± 2.24 | -24.70 ± 1.95 |
| The 3 frames after the last consonant of the clip, dB | -35.74 ± 1.83 | -49.81 ± 0.78 | -41.79 ± 0.77 | -42.40 ± 0.68 | -37.25 ± 1.02 |
| Largest sample step after it, share of the largest step of the clip | 0.02 ± 0.01 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 |
| Frames of the last sound of the clip, any sound | 14.02 ± 1.11 | 12.55 ± 0.62 | 12.55 ± 0.62 | 14.09 ± 0.70 | 14.09 ± 0.70 |
| Its fade: last time at -6 dB to first time at -20 dB, ms | 31.55 ± 4.14 | 27.28 ± 2.78 | 27.58 ± 2.72 | 30.29 ± 2.63 | 32.85 ± 2.76 |
| The 3 frames after it, dB | -35.79 ± 1.09 | -49.81 ± 0.47 | -47.01 ± 0.71 | -47.74 ± 0.69 | -37.85 ± 0.59 |
| UTMOS | 3.20 ± 0.05 | 2.50 ± 0.03 | 2.50 ± 0.03 | 2.50 ± 0.03 | 2.48 ± 0.03 |

- UTMOS, model, lift 8, x1, tail 0 minus model with none, same clips: -0.001 ± 0.004.
- UTMOS, model, lift 8, x1.12, tail 0 minus model with none, same clips: -0.002 ± 0.010.
- UTMOS, model, lift 8, x1.12, tail 44 minus model with none, same clips: -0.027 ± 0.012.
- Reader: the audio of `t7-clartts-24k-hp70` with the frames of its alignment. Model: its own frames. The levels are on the 24 kHz
  audio; UTMOS is on 16 kHz audio with the speech at -23 dBFS, as in `quality.py`.
- Date: 2026-12-14. Command: `uv run ends.py --onnx hadith-tts-0.1.onnx --name ends-0.1.2`. CPU, 2 threads.
