# Benchmarks of version 0.3.0

Version 0.3.0 is the file of version 0.2.0 (the same weights, step 70,000 of the third training) with one change in the
pitch of voice 1: each phrase gets a straight line of pitch, drawn at random for that phrase, added to the pitch that the
model predicts. The file is `hadith-tts-0.3.0.onnx`, SHA-256
`e8e18bb284aaa87674911c24caf93574851adcf405c04e19240dc7ba3d186896`, 21,384,177 bytes, 4,539,979 parameters.

Voice 0 is not changed: with the same noise its audio is equal to that of version 0.2.0 sample for sample. Thus its values
are those of `results/release-0.2.0.md`.

All values are machine measures. No person listened for them.

## Why the change

In version 0.2.0 the pitch of voice 1 falls too far in each phrase, and each phrase has the same melody. The speech that
voice 1 learned from has a slope for each phrase that is mostly random: two runs of the larger model on the same text gave
slopes with a correlation of 0.05. The small model learned only the part that it can predict, and its loss terms made one
steep fall from the rest. A random line for each phrase gives the spread of the slopes back.

- The line is a straight line in semitones over the voiced frames of a phrase (from one pause mark to the next), with its
  centre at the middle of the phrase. Phrases with fewer than 30 voiced frames get no line.
- Its slope is drawn from a normal distribution with a mean of +1.61 and a standard deviation of 2.67 semitones over the
  phrase. These are the values of the training speech of voice 1, measured against the prediction of the model.
- The draw comes from the sounds of the phrase, not from a random number. The same text always gets the same melody.
- The file `hadith-tts-0.3.0.json` has these values in the field `line`.

## Pitch and quality, paired against version 0.2.0

The final suite: 1,000 hadith of the six books that were not used before this release, voice 1, at the level and with the
end processing of `synth.py`. Each difference is paired text by text, with a 95% interval. The suite was opened one time,
after the rules were written. All gate outputs are in `results/gate-line-a.md`.

| Measure | 0.2.0 | 0.3.0 | Difference |
| --- | ---: | ---: | --- |
| Fall of the pitch in a phrase, semitones (the speech that voice 1 learned from: -2.74) | -4.17 | -2.37 | +1.80 [+1.71, +1.89] |
| Median correlation between the melodies of two phrases of a text | 0.324 | 0.207 | -0.117 [-0.123, -0.112] |
| Share of very low pitch at phrase ends | 0.222 | 0.159 | -0.064 [-0.068, -0.060] |
| Spread of the pitch, semitones | 2.79 | 2.69 | -0.10 [-0.11, -0.09] |
| Word error rate (Whisper large-v3, each part alone) | 2.58% | 2.62% | +0.04 [-0.01, +0.10] points |
| Word error rate (FastConformer) | 2.98% | 3.04% | +0.07 [+0.00, +0.14] points |
| Word error rate of the narrator names | 4.18% | 4.31% | +0.13 [-0.03, +0.31] points |
| UTMOS naturalness | 2.583 | 2.544 | -0.039 [-0.041, -0.037] |

- **The pitch measures moved toward the speech that voice 1 learned from.** The fall is now less steep than in that
  speech (-2.37 against -2.74).
- **UTMOS is lower by 0.04.** The difference is small, but it is in every run and with each random draw. The decoder of the
  model gets a pitch that it did not predict.
- The word error rates show no change larger than the margin of the gate (0.5 points; 1 point for the names).
- The same rules passed on 300 development texts (voice 0 and voice 1) and on the 1,000 texts of the regression suite.

## The benchmarks of version 0.2.0, again for voice 1

The methods, the texts and the tools of `results/release-0.2.0.md`, with the new file. The audio has no processing at the
stops (`--lift-ends 0 --tail 0`).

| Measure | 0.2.0, voice 1 | 0.3.0, voice 1 | Reader |
| --- | ---: | ---: | ---: |
| Word error rate, 205 test texts | 2.89% | 2.89% | 9.50% |
| Character error rate, the same | 0.65% | 0.65% | 3.32% |
| Word error rate, 204 hadith | 2.44% | 2.46% | - |
| Narrator chains / body of the 204 hadith | 2.75% / 2.17% | 2.75% / 2.21% | - |
| UTMOS naturalness, 203 test clips | 2.71 ± 0.03 | 2.67 ± 0.03 | 3.20 ± 0.05 |
| DNSMOS speech / background / overall | 3.53 / 4.09 / 3.27 | 3.53 / 4.09 / 3.27 | 3.56 / 3.98 / 3.24 |
| Pauses below speech, dB | 55.8 | 55.8 | 38.9 |
| Doubtful vowels (4,429 vowels) | 0.23% | 0.23% | 3.32% |
| Words with start and end within 20 / 40 / 80 ms of a forced alignment | 94.9% / 99.2% / 99.9% | 95.1% / 99.1% / 99.8% | - |

- The error rates on the 205 test texts are the same to two decimals. 400 of the 410 recognised texts are equal for the two
  files, and the other 10 differ in both directions. The equal sum is a coincidence.
- Files: `results/line-a-voice1.md`, `results/line-a-voice1-hadith.md`, `results/quality-released-0.3.0-voice1.md`,
  `results/vowel-model-line-a-voice1.md`, `results/timestamps-line-a-voice1.md`.

## Speed of the computation

Seconds of audio for each second of ONNX synthesis, one thread of an Intel i7-9750H, the first 50 test texts
(`uv run eval.py --speed`). The files were measured one after the other, two times each, while other programs were in use.

| File and voice | First run | Second run |
| --- | ---: | ---: |
| 0.2.0, voice 0 | 63.5 (load 3.3) | 48.1 (load 4.5) |
| 0.2.0, voice 1 | 62.4 (load 3.0) | 38.6 (load 7.6) |
| 0.3.0, voice 0 | 48.3 (load 4.1) | 57.2 (load 6.4) |
| 0.3.0, voice 1 | 57.7 (load 3.8) | 31.4 (load 11.1) |

The values follow the load of the computer more than the file. No clear difference between the files is shown, and each
value is above the target of 30. No phone was measured.

## Known limits

- The line is random. A phrase can get a rising pitch where a reader would fall, and no person listened for this.
- The limits of voice 1 in `results/release-0.2.0.md` stay: it is far below the speech that it learned from (UTMOS), and the
  sound at the end of a sentence can be creaky.
