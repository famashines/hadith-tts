# Benchmarks of version 0.2.0

Version 0.2.0 is step 70,000 of the third training, as an ONNX file (SHA-256
`899c48d01103e3de24bca1a674d85a68f367de6255f4f1b47c9d910c6ff7180a`). It has two voices:

- **voice 0** (the default): the voice of version 0.1, learned from the recordings of the reader of ClArTTS.
- **voice 1**: a machine voice, designed from a text description with VoxCPM2. It is not a recording of a person.

`results/release.md` has the benchmarks of version 0.1 and the description of each method. Here the methods, the texts
and the tools are the same. The values of version 0.1 and of the reader come from that file, if no other source is given.
The values are for the audio of the model with no processing at the stops (`--lift-ends 0 --tail 0`).

## Main table

| Measure | Reader | Version 0.1 | **0.2.0, voice 0** | **0.2.0, voice 1** |
| --- | ---: | ---: | ---: | ---: |
| Parameters | - | 4,539,595 | **4,539,979** | the same file |
| ONNX file, bytes | - | 21,371,110 | **21,372,646** | the same file |
| Word error rate, 205 test texts | 9.50% | 4.90% | **4.49%** | **2.89%** |
| Character error rate, the same | 3.32% | 1.68% | **1.08%** | **0.65%** |
| Word error rate, 204 hadith | - | 4.10% | **3.76%** | **2.44%** |
| Character error rate, the same | - | 1.07% | **1.07%** | **0.53%** |
| UTMOS naturalness, 1 to 5 | 3.20 | 2.50 | **2.50** | **2.71** |
| Doubtful vowels | 3.32% | 1.65% | **1.42%** | **0.23%** |
| Word times within 40 ms of a forced alignment | - | 98.0% | **99.5%** | **99.2%** |

How to read the table:

- **Voice 1 has a better value than version 0.1 in each quality row of this table. Voice 0 is not better on UTMOS.**
- **No voice has the naturalness of a recording.** UTMOS is 2.50 and 2.71, and the recordings have 3.20.
- A lower error rate than the reader does not mean a better voice. The recogniser is weak on Classical Arabic, and most of
  its errors on the real recordings are its own.
- The noise inside the model is new in each call, so two runs of the same file do not give the same error rate. The file of
  version 0.1 gave 4.90% in the run of its release and 4.66% in the run of the next section. Thus a difference of some
  tenths of a point in this table is not a proof. The paired comparison in the next section has the intervals.
- No person listened for these values.

## Which differences are sure

Both files say the same texts in one run, and each difference is paired text by text, with a 95% interval. All rows are in
`results/task5-final-arm-2-step-70000.md`.

| Measure, against version 0.1 | Version 0.1 | Voice 0 | Voice 1 |
| --- | ---: | --- | --- |
| UTMOS, 171 validation clips | 2.500 | 2.507: no clear change (+0.007 ± 0.019) | 2.680: better (+0.180 ± 0.035) |
| Doubtful vowels, validation clips | 1.74% | 1.41%: no clear change (p = 0.058) | 0.08%: better |
| Spread of the pitch, semitones, validation clips | 1.94 | 1.95: no clear change (+0.010 ± 0.045) | 2.61: wider (+0.676 ± 0.081) |
| Word error rate, 205 test texts | 4.66% | 4.19%: no clear change (-0.47 ± 0.82 points) | 3.19%: better (-1.48 ± 1.01) |
| Character error rate, 205 test texts | 1.64% | 1.04%: no clear change (-0.59 ± 0.52; with time stamps 1.08% for both) | 0.71%: better (-0.93 ± 0.53) |
| Word error rate, 204 hadith | 4.04% | 3.64%: better (-0.40 ± 0.31) | 2.44%: better (-1.60 ± 0.34) |
| Names that the recogniser writes in another way, 564 places | 13.8% | 13.5%: no clear change (-0.4 ± 2.3) | 6.4%: better (-7.4 ± 3.1) |

- The name set has 300 narrator names that are not in the training. The gain on names is for voice 1 only. Voice 0 learned
  from the same new text and has no clear change, so the gain can come from the clearer voice and not from knowledge of the
  names.
- A recogniser that gets the time stamps and 300 ms of silence before each clip gives smaller differences on the 205 test
  texts: 4.43% for version 0.1 and for voice 0, and 3.36% for voice 1.

## Naturalness and noise, 203 test clips

| | Reader | Version 0.1 | Voice 0 | Voice 1 |
| --- | ---: | ---: | ---: | ---: |
| UTMOS naturalness | 3.20 ± 0.05 | 2.50 ± 0.03 | 2.50 ± 0.03 | 2.71 ± 0.03 |
| DNSMOS speech | 3.56 ± 0.02 | 3.42 ± 0.02 | 3.41 ± 0.02 | 3.53 ± 0.01 |
| DNSMOS background | 3.98 ± 0.03 | 4.12 ± 0.01 | 4.12 ± 0.01 | 4.09 ± 0.01 |
| DNSMOS overall | 3.24 ± 0.02 | 3.20 ± 0.02 | 3.18 ± 0.02 | 3.27 ± 0.01 |
| Pauses below speech, dB | 38.9 ± 1.1 | 54.4 ± 0.7 | 53.0 ± 0.8 | 55.8 ± 0.5 |

These scores were trained on other languages.

## Error rates, all runs

| Set, word / character error rate | Version 0.1 | Voice 0 | Voice 1 |
| --- | ---: | ---: | ---: |
| Test texts, no added commas | 4.90% / 1.68% | 4.49% / 1.08% | 2.89% / 0.65% |
| Test texts, real use | 4.90% / 1.57% | 4.07% / 0.97% | 2.83% / 0.64% |
| Hadith | 4.10% / 1.07% | 3.76% / 1.07% | 2.44% / 0.53% |

In the hadith set, the narrator chains have a word error rate of 4.47% (voice 0) and 2.75% (voice 1), and the bodies have
3.23% and 2.17%.

## Word times, 1,694 words

| | Version 0.1 | Voice 0 | Voice 1 |
| --- | ---: | ---: | ---: |
| Words with start and end both within 20 ms | - | 91.9% | 94.9% |
| Within 40 ms | 98.0% | 99.5% | 99.2% |
| Within 80 ms | - | 99.8% | 99.9% |
| Median error, word start / end | 0 / 11 ms | 0 / 11 ms | 0 / 11 ms |

This is agreement with the aligner. No person marked a word start.

## Speed of the computation

Seconds of audio for each second of ONNX synthesis, one thread of an Intel i7-9750H (a laptop of 2019). The two files were
measured one after the other, two times each, while other programs were in use (load average 4 to 5.4).

| File | First run | Second run |
| --- | ---: | ---: |
| Version 0.1 | 46.1 | 42.7 |
| Version 0.2.0, voice 0 | 42.6 | 46.3 |
| Version 0.2.0, voice 1 | 43.9 | 53.6 |

So the new file is as fast as the old one. The value of 67 of version 0.1 is from a computer with no other job. No phone was
measured.

## Reading speed

The length of the speech sounds of the model divided by the mean length of the reader of ClArTTS for the same sounds in the
same place of a word. 1.00 is the pace of the reader, and a higher value is slower.

| Text | Voice 0, speed 1 | 0.95 | **0.93** | 0.91 | Voice 1, speed 1.1 | 1.05 | **1** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| the test clips | 0.971 | 1.017 | 1.036 | 1.058 | 0.982 | 1.035 | 1.092 |
| Tirmidhi 441 (15 words) | 0.992 | 1.047 | 1.065 | 1.089 | 0.997 | 1.051 | 1.099 |
| Bukhari 1 | 0.943 | 0.990 | 1.006 | 1.028 | 1.000 | 1.058 | 1.120 |
| Tirmidhi 3149 | 0.945 | 0.990 | 1.010 | 1.031 | 0.985 | 1.039 | 1.094 |
| Tirmidhi 3180 | 0.936 | 0.980 | 0.998 | 1.017 | 0.984 | 1.036 | 1.093 |

- **Voice 0:** use speed 0.93 for a long hadith (version 0.1: 0.91), and speed 1 for a short one.
- **Voice 1:** at speed 1 it is 9 to 12% slower than the reader of ClArTTS. This is its own pace. Speed 1.1 gives the pace
  of that reader, for short and for long texts.

## The end of a sentence

`synth.py` makes the last sound before a stop louder (`--lift-ends`) and adds a short room decay (`--tail`). Voice 1 has its
own values. With them, the first three quarters of its last sound at the end of a clip are 0.2 to 1.1 dB under the clips of
VoxCPM2 that it learned from; with the values of voice 0 they are 1.9 to 2.4 dB under them (`results/task10-levels.md`, 399
places in training texts). The recogniser, the vowel check and UTMOS show no loss (`results/task10-guard.md`).

The rows "Its fade, ms" of `results/task5-final-arm-2-step-70000.md` do not compare the two voices: the window of 5 ms is
shorter than one period of the pitch of voice 1 at the end of a sentence, so the value is the first gap between two pulses.

## Known limits of voice 1

- It is far below the clips of VoxCPM2 that it learned from: UTMOS 2.60 against 3.13 on 42 clips. It closes 20% of the
  distance from version 0.1 to these clips.
- It has more doubtful consonants than these clips: 4.8% against 1.2%.
- The sound at the end of a sentence has deep gaps between the pulses of the voice. This can be a creaky voice. It was not
  examined.

## What is not measured

- No listener test, so no claim that a voice sounds natural.
- No check of the vowels or the text rules by a reader of Classical Arabic.
- No word times marked by a person.
- No speed on a phone.

## Commands

```
uv run eval.py --onnx hadith-tts-0.2.0.onnx --name step-70000 --voice 1 --device cuda
uv run eval.py --onnx hadith-tts-0.2.0.onnx --name step-70000 --voice 1 --hadith --device cuda
uv run quality.py --model step-70000-voice1=hadith-tts-0.2.0.onnx --voice 1 --name quality-released-0.2.0-voice1
uv run vowels.py --onnx hadith-tts-0.2.0.onnx --name step-70000 --voice 1
uv run timestamps.py --onnx hadith-tts-0.2.0.onnx --name step-70000-voice1 --voice 1
uv run lengths.py --onnx hadith-tts-0.2.0.onnx --voice 1 --speed 1
```

For voice 0 use `--voice 0`. Date: 2026-12-16.
