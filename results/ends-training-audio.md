# The last consonant before a pause

The 203 ClArTTS test clips that the data step accepted. Mean ± 95% interval over the clips. The places are those that
`synth.py --lift-ends` changes: `b`, `d` or a voiceless consonant but `s`, `ʃ`, `sˤ`, that the model follows with a pause of 4 frames or more.
70 clips have such a consonant at the clip end, 47 have one before a pause in the clip.

| Measure | reader | model, lift 0 dB | model, lift 6 dB | model, lift 8 dB |
| --- | ---: | ---: | ---: | ---: |
| Last consonant at the clip end, dB against the speech of the clip | -21.07 ± 2.81 | -23.82 ± 1.76 | -22.31 ± 1.68 | -21.76 ± 1.66 |
| Its second half, dB | -27.99 ± 2.56 | -33.03 ± 1.75 | -29.37 ± 1.72 | -28.12 ± 1.72 |
| Last consonant before a pause in the clip, dB | -23.93 ± 3.38 | -26.13 ± 2.48 | -24.25 ± 2.36 | -23.57 ± 2.32 |
| Its second half, dB | -27.84 ± 3.18 | -33.04 ± 2.19 | -29.37 ± 2.15 | -28.12 ± 2.14 |
| The 3 frames after the last consonant of the clip, dB | -44.31 ± 1.16 | -49.80 ± 0.78 | -43.80 ± 0.78 | -41.80 ± 0.78 |
| Largest sample step after it, share of the largest step of the clip | 0.01 ± 0.01 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 |
| UTMOS | 3.16 ± 0.04 | 2.50 ± 0.03 | 2.50 ± 0.03 | 2.50 ± 0.03 |

- UTMOS, model, lift 6 dB minus lift 0 dB, same clips: -0.000 ± 0.001.
- UTMOS, model, lift 8 dB minus lift 0 dB, same clips: -0.001 ± 0.001.
- Reader: the audio of `t7-clartts-24k-hp70-afftdn20-low2000` with the frames of its alignment. Model: its own frames. The levels are on the 24 kHz
  audio; UTMOS is on 16 kHz audio with the speech at -23 dBFS, as in `quality.py`.
- Date: 2026-12-14. Command: `uv run ends.py --onnx hadith-tts-0.1.onnx --lift 6 8 --name ends-training-audio`. CPU, 2 threads.
