# Benchmarks of version 0.1

Version 0.1 is a text-to-speech model for Classical Arabic with one voice: step 55,000 of its training, as an ONNX
file (SHA-256 `bf8931669c65415ee928b8d24bd380d85adbc888d886a51b64eadf430608a79a`). Step 45,000 is the last state of the
first training, and the state that version 0.1 had to beat.

- **reader**: the recordings of the person whose voice the model learned, 24 kHz, high-pass 70 Hz.
- **tiny-voca-ar**: an Arabic model of the same design, trained by others on synthetic audio, with its own front end.
- **test clips**: 205 sentences of the reader's book (1,694 words) that no training step used.

## Main table

| Measure | reader | tiny-voca-ar | step 45,000 | **version 0.1** |
| --- | ---: | ---: | ---: | ---: |
| Parameters | - | 4.54 million | 4.54 million | **4.54 million** |
| ONNX file | - | 21.4 MB | 21.4 MB | **21.4 MB** |
| Speed, one CPU thread, times real time | - | - | 63 | **67** |
| Word error rate, test clips | 9.50% | 4.37% | 4.25% | **4.90%** |
| Character error rate, test clips | 3.32% | 1.25% | 1.13% | **1.68%** |
| UTMOS naturalness, 1 to 5 | 3.20 | 2.03 | 2.29 | **2.50** |
| Word times within 40 ms of a forced alignment | - | - | 98.3% | **98.0%** |

The voice is not near a native reader: see UTMOS. On the test clips version 0.1 has more wrong characters than step
45,000: see "Against step 45,000".

## Targets

The targets were set before the model was trained.

| Goal | Target | Version 0.1 | Result |
| --- | --- | --- | --- |
| Light | about 5 million parameters, under 25 MB | 4.54 million, 21.4 MB | pass |
| Very fast | 30 times real time or more on one CPU thread | 67 times, on a laptop, not on a phone | pass on this computer |
| Robust | test clips: word error rate 11.5% or less and character error rate 4.3% or less | 4.90% and 1.68% | pass |
| Robust, the aim | as `tiny-voca-ar` gets: 5.4% and 1.6% or less, no added commas | 4.90% and 1.68% | words met, **characters not met** (real use: 1.57%) |
| Word times 1 | start and end within 40 ms of a forced alignment, for 95% of the words | 98.0% | pass |
| Word times 2 | 60 ms or less for 95% of 100 word starts marked by a person | not measured | **not measured** |
| Near-native | a score from native listeners near that of real recordings | no listener test | **not shown** |

## Size

The number of weights in the ONNX file and the size of the file (1 MB = 1,000,000 bytes).

## Speed

Seconds of audio for each second of ONNX synthesis on one CPU thread of an Intel i7-9750H (a laptop of 2019), median
of 3 passes over the first 50 test texts, with no other measure running. The time of the text front end is not
counted. No phone was measured. Version 0.1 and step 45,000 have the same design and size, so the difference between
63 and 67 is the noise of the measure.

## Word and character error rate

The model says a text, a speech recogniser (Whisper large-v3, beam 5, temperature 0) writes down what it hears, and
the two texts are compared after all vowel marks are removed. The rate is all errors divided by all reference words or
characters. "No added commas" gives each sentence to the model as it is; "real use" lets the front end add its pauses.

| Set, WER / CER | reader | tiny-voca-ar | step 45,000 | version 0.1 |
| --- | ---: | ---: | ---: | ---: |
| Test clips, no added commas | 9.50% / 3.32% | 4.37% / 1.25% | 4.25% / 1.13% | 4.90% / 1.68% |
| Test clips, real use | - | - | 4.55% / 1.22% | 4.90% / 1.57% |
| Hadith | - | - | 3.91% / 1.05% | 4.10% / 1.07% |

The hadith set is 204 hadith, 34 from each of the six books, with their narrator chains: 12,887 words that the model
says in 859 parts. No person reads these hadith, so there is no rate of a reader.

The recogniser is weak on Classical Arabic: most of its errors on the real recordings are its own. A lower rate than
the reader does not mean a better voice. These rates show that the words are there, not that the vowels are right.

## Naturalness and noise

UTMOS (the UTMOS22 strong model) and DNSMOS (P.835: speech, background, overall) give a machine score from 1 to 5. The
audio is 16 kHz at -23 dBFS. "Pauses below speech" is the distance from the level of the speech to the level of the
pauses; a higher value is a quieter pause. The set is the 203 test clips that passed the alignment of the recordings.
Mean and 95% interval.

| | reader | tiny-voca-ar | step 45,000 | version 0.1 |
| --- | ---: | ---: | ---: | ---: |
| UTMOS naturalness | 3.20 ± 0.05 | 2.03 ± 0.03 | 2.29 ± 0.04 | 2.50 ± 0.03 |
| DNSMOS speech | 3.56 ± 0.02 | 3.34 ± 0.01 | 3.44 ± 0.01 | 3.42 ± 0.02 |
| DNSMOS background | 3.98 ± 0.03 | 4.11 ± 0.01 | 4.08 ± 0.01 | 4.12 ± 0.01 |
| DNSMOS overall | 3.24 ± 0.02 | 3.11 ± 0.01 | 3.19 ± 0.02 | 3.20 ± 0.02 |
| Pauses below speech, dB | 38.9 ± 1.1 | 94.6 ± 0.4 | 45.5 ± 0.9 | 54.4 ± 0.7 |

These scores were trained on other languages. No person judged the voice for these numbers.

## Vowels

A second recogniser (wav2vec2-lv-60-espeak-cv-ft) aligns the audio with the sounds of the text. A vowel is doubtful
when another vowel of the same length fits its place better by a margin of 1.0 in the log score. The set is the 4,429
vowels of the 203 test clips. The method finds 82% to 90% of the wrong short vowels that are put in on purpose.

| | reader | step 45,000 | version 0.1 |
| --- | ---: | ---: | ---: |
| Doubtful vowels | 3.32% | 1.51% | 1.65% |

A low share does not show that each vowel is right. No reader of Classical Arabic checked the audio or the text rules.

## Word times

The model gives the length of each sound, so it gives the start and end of each word. The check compares these times
with a forced alignment of the same audio by the second recogniser, on the 205 test texts (1,694 words).

| | step 45,000 | version 0.1 |
| --- | ---: | ---: |
| Words with start and end both within 40 ms | 98.3% | 98.0% |
| Median error, word start / end | 0 / 11 ms | 0 / 11 ms |
| 95th percentile, word start / end | 11 / 21 ms | 11 / 21 ms |

This is agreement with the aligner, not accuracy to the ear: the model learned its sound lengths from the same
aligner. No word start was marked by a person.

## Reading speed for long texts

The speed input of the model sets the pace; a value below 1 is slower. At speed 1.0 version 0.1 reads long hadith
about 8 to 9% faster than the reader says the same sounds. **Use speed 0.91 for a long hadith.** A short text is near
the reader's pace at speed 1.0. The table gives the length of the speech sounds of the model divided by the reader's
mean length for the same sounds in the same place of a word (1.00 is the pace of the reader; a higher value is slower).

| Text | speed 1.0 | 0.95 | 0.91 |
| --- | ---: | ---: | ---: |
| the test clips | 0.958 | 1.005 | 1.045 |
| Tirmidhi 441 (15 words) | 0.979 | 1.035 | 1.085 |
| Bukhari 1 | 0.911 | 0.960 | 0.997 |
| Tirmidhi 3149 | 0.921 | 0.968 | 1.007 |
| Tirmidhi 3180 | 0.910 | 0.956 | 0.992 |

Tool: `lengths.py`.

## Against step 45,000

Both states say the same test texts, so each difference is paired text by text. These are reported values. That word and character error rate do not decide the choice was fixed before the training.

| Measure, version 0.1 minus step 45,000 | Difference, 95% interval | Reading |
| --- | ---: | --- |
| Character error rate, test clips, no added commas | +0.56 points (+0.15 to +1.03) | **worse** |
| Word error rate, test clips, no added commas | +0.65 points (-0.06 to +1.42) | not outside the noise |
| Word error rate, hadith set | +0.19 points (-0.09 to +0.46) | level |
| Character error rate, hadith set | +0.01 points (-0.12 to +0.11) | level |
| UTMOS, 203 test clips | +0.215 ± 0.023 | better |
| DNSMOS speech | -0.017 ± 0.014 | slightly worse |

The recogniser misses 13 words of version 0.1 and 5 words of step 45,000 on the test clips. 5 of the 13 are the first
word of a sentence. The cause is not known.

## How version 0.1 was chosen

The states of the second training were compared on 171 other sentences of the book (not the test clips), each sentence
against the same sentence of step 45,000. A state had to pass: no lower UTMOS; no more `s`, `sh`, `f`, `th` sounds or
vowels that the second recogniser doubts; and no loss of more than 1.5 dB in the frequency bands of `s`, `sh`, `f`,
`th`. Version 0.1 against step 45,000 on these sentences: UTMOS +0.214 ± 0.022, pauses quieter by 8.2 dB, doubtful
`s sh f th` 3.2% (step 45,000: 3.2%), doubtful vowels 1.74% (step 45,000: 1.79%).

One rule was read after the training run, by a project decision of 2026-12-13. The band rule says that the level stays
within 1.5 dB of step 45,000. The `s` of version 0.1 is 2.3 dB stronger, which is nearer to the reader, and the
decision counts a change toward the reader as no loss. With the rule read in both directions, the choice is step 57,500
and not version 0.1; step 57,500 had more doubtful vowels and a lower UTMOS than version 0.1. Step 60,000 lost more
than 1.5 dB in `sh` and `th` and is out under both readings.

## What is not measured

- No listener test, so no claim that the voice sounds native.
- No check of the vowels or the text rules by a reader of Classical Arabic.
- No word times marked by a person.
- No speed on a phone.
