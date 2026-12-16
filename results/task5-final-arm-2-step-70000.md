# Task 5: final-arm-2-step-70000

Result: success: each gate passes, and voice 1 has a higher UTMOS than voice 0 and step 55,000.

Names, the aim of version 0.2, against step 55,000:

- Voice 0, no timestamps: 13.8% -> 13.5% of 564 places, -0.4 ± 2.3 points; 300 names: 16 worse, 19 better, p=0.736. Not shown.
- Voice 0, timestamps, 300 ms lead: 12.4% -> 12.8% of 564 places, +0.4 ± 2.2 points; 300 names: 16 worse, 15 better, p=1. Not shown.
- Voice 1, no timestamps: 13.8% -> 6.4% of 564 places, -7.4 ± 3.1 points; 300 names: 8 worse, 39 better, p=5.54e-06. Reached.
- Voice 1, timestamps, 300 ms lead: 12.4% -> 6.6% of 564 places, -5.9 ± 2.9 points; 300 names: 10 worse, 36 better, p=0.000156. Reached.

Failed gates: none.

Not clear: none.

The texts of the pilot were not kept out of the b1 training list, so that set is not unseen for voice 1.

Whisper on cuda. Model: `899c48d01103e3de24bca1a674d85a68f367de6255f4f1b47c9d910c6ff7180a`.

## Voice 0 against step 55,000, ClArTTS validation

| Measure | Base -> new | Result |
| --- | --- | --- |
| UTMOS | 2.500 -> 2.507, +0.007 ± 0.019 | pass |
| Doubtful `s ʃ f θ` | 3.19% -> 3.19% of 407, 4 worse, 4 better, p=1 | pass |
| Doubtful `x ħ sˤ` | 10.50% -> 9.00% of 200, 4 worse, 7 better, p=0.549 | pass |
| Doubtful vowels | 1.74% -> 1.41% of 3683, 11 worse, 23 better, p=0.0576 | pass |
| Long minus short vowels, frames | 5.07 -> 4.95, -0.12 ± 0.11 | pass |

## Voice 1 against voice 0, ClArTTS validation

| Measure | Base -> new | Result |
| --- | --- | --- |
| UTMOS | 2.507 -> 2.680, +0.173 ± 0.036 | pass, better |
| Doubtful `s ʃ f θ` | 3.19% -> 2.70% of 407, 7 worse, 9 better, p=0.804 | pass |
| Doubtful `x ħ sˤ` | 9.00% -> 8.50% of 200, 6 worse, 7 better, p=1 | pass |
| Doubtful vowels | 1.41% -> 0.08% of 3683, 1 worse, 50 better, p=4.62e-14 | pass, better |
| Long minus short vowels, frames | 4.95 -> 6.55, +1.60 ± 0.16 | reported |

## Voice 1 against step 55,000, ClArTTS validation

| Measure | Base -> new | Result |
| --- | --- | --- |
| UTMOS | 2.500 -> 2.680, +0.180 ± 0.035 | pass, better |
| Doubtful `s ʃ f θ` | 3.19% -> 2.70% of 407, 7 worse, 9 better, p=0.804 | pass |
| Doubtful `x ħ sˤ` | 10.50% -> 8.50% of 200, 6 worse, 10 better, p=0.454 | pass |
| Doubtful vowels | 1.74% -> 0.08% of 3683, 2 worse, 63 better, p=1.16e-16 | pass, better |
| Long minus short vowels, frames | 5.07 -> 6.55, +1.48 ± 0.18 | reported |

## Voice 1 against its teacher clips, b1 validation

| Measure | Base -> new | Result |
| --- | --- | --- |
| Long minus short vowels against the teacher labels, frames | 6.23 -> 6.28, +0.04 ± 0.54 (42 clips) | pass |

## Voice 0 against step 55,000, test

| Measure | Base -> new | Result |
| --- | --- | --- |
| WER, no timestamps | 4.66% -> 4.19%, -0.47 ± 0.82 points | pass |
| WER, timestamps, 300 ms lead | 4.43% -> 4.43%, +0.00 ± 0.66 points | pass |
| CER, no timestamps | 1.64% -> 1.04%, -0.59 ± 0.52 points | pass |
| CER, timestamps, 300 ms lead | 1.08% -> 1.08%, +0.00 ± 0.15 points | pass |

## Voice 1 against voice 0, test

| Measure | Base -> new | Result |
| --- | --- | --- |
| WER, no timestamps | 4.19% -> 3.19%, -1.00 ± 1.10 points | pass |
| WER, timestamps, 300 ms lead | 4.43% -> 3.36%, -1.06 ± 1.12 points | pass |
| CER, no timestamps | 1.04% -> 0.71%, -0.33 ± 0.28 points | pass, better |
| CER, timestamps, 300 ms lead | 1.08% -> 0.75%, -0.33 ± 0.27 points | pass, better |

## Voice 1 against step 55,000, test

| Measure | Base -> new | Result |
| --- | --- | --- |
| WER, no timestamps | 4.66% -> 3.19%, -1.48 ± 1.01 points | pass, better |
| WER, timestamps, 300 ms lead | 4.43% -> 3.36%, -1.06 ± 1.03 points | pass, better |
| CER, no timestamps | 1.64% -> 0.71%, -0.93 ± 0.53 points | pass, better |
| CER, timestamps, 300 ms lead | 1.08% -> 0.75%, -0.33 ± 0.26 points | pass, better |

## Voice 0 against step 55,000, hadith

| Measure | Base -> new | Result |
| --- | --- | --- |
| WER, no timestamps | 4.04% -> 3.64%, -0.40 ± 0.31 points | pass, better |
| WER, timestamps, 300 ms lead | 3.93% -> 3.48%, -0.44 ± 0.25 points | pass, better |
| CER, no timestamps | 1.06% -> 1.03%, -0.03 ± 0.13 points | pass |
| CER, timestamps, 300 ms lead | 0.98% -> 0.88%, -0.09 ± 0.08 points | pass |

## Voice 1 against voice 0, hadith

| Measure | Base -> new | Result |
| --- | --- | --- |
| WER, no timestamps | 3.64% -> 2.44%, -1.20 ± 0.29 points | pass, better |
| WER, timestamps, 300 ms lead | 3.48% -> 2.36%, -1.13 ± 0.25 points | pass, better |
| CER, no timestamps | 1.03% -> 0.53%, -0.50 ± 0.14 points | pass, better |
| CER, timestamps, 300 ms lead | 0.88% -> 0.50%, -0.38 ± 0.08 points | pass, better |

## Voice 1 against step 55,000, hadith

| Measure | Base -> new | Result |
| --- | --- | --- |
| WER, no timestamps | 4.04% -> 2.44%, -1.60 ± 0.34 points | pass, better |
| WER, timestamps, 300 ms lead | 3.93% -> 2.36%, -1.57 ± 0.32 points | pass, better |
| CER, no timestamps | 1.06% -> 0.53%, -0.53 ± 0.12 points | pass, better |
| CER, timestamps, 300 ms lead | 0.98% -> 0.50%, -0.48 ± 0.10 points | pass, better |

## Voice 0 against step 55,000, names

| Measure | Base -> new | Result |
| --- | --- | --- |
| WER, no timestamps | 5.36% -> 5.02%, -0.34 ± 0.49 points | pass |
| WER, timestamps, 300 ms lead | 5.26% -> 4.85%, -0.41 ± 0.32 points | pass |
| CER, no timestamps | 1.41% -> 1.38%, -0.03 ± 0.35 points | pass |
| CER, timestamps, 300 ms lead | 1.37% -> 1.24%, -0.13 ± 0.13 points | pass |
| Name words written in another way, no timestamps | 13.8% -> 13.5% of 564 places, -0.4 ± 2.3 points; 300 names: 16 worse, 19 better, p=0.736 | pass |
| Name words written in another way, timestamps, 300 ms lead | 12.4% -> 12.8% of 564 places, +0.4 ± 2.2 points; 300 names: 16 worse, 15 better, p=1 | pass |

## Voice 1 against voice 0, names

| Measure | Base -> new | Result |
| --- | --- | --- |
| WER, no timestamps | 5.02% -> 3.24%, -1.78 ± 0.51 points | pass, better |
| WER, timestamps, 300 ms lead | 4.85% -> 3.21%, -1.64 ± 0.38 points | pass, better |
| CER, no timestamps | 1.38% -> 0.73%, -0.65 ± 0.34 points | pass, better |
| CER, timestamps, 300 ms lead | 1.24% -> 0.72%, -0.52 ± 0.13 points | pass, better |
| Name words written in another way, no timestamps | 13.5% -> 6.4% of 564 places, -7.1 ± 3.1 points; 300 names: 10 worse, 41 better, p=1.47e-05 | pass, better |
| Name words written in another way, timestamps, 300 ms lead | 12.8% -> 6.6% of 564 places, -6.2 ± 2.9 points; 300 names: 10 worse, 38 better, p=6.17e-05 | pass, better |

## Voice 1 against step 55,000, names

| Measure | Base -> new | Result |
| --- | --- | --- |
| WER, no timestamps | 5.36% -> 3.24%, -2.12 ± 0.41 points | pass, better |
| WER, timestamps, 300 ms lead | 5.26% -> 3.21%, -2.05 ± 0.39 points | pass, better |
| CER, no timestamps | 1.41% -> 0.73%, -0.68 ± 0.13 points | pass, better |
| CER, timestamps, 300 ms lead | 1.37% -> 0.72%, -0.66 ± 0.15 points | pass, better |
| Name words written in another way, no timestamps | 13.8% -> 6.4% of 564 places, -7.4 ± 3.1 points; 300 names: 8 worse, 39 better, p=5.54e-06 | pass, better |
| Name words written in another way, timestamps, 300 ms lead | 12.4% -> 6.6% of 564 places, -5.9 ± 2.9 points; 300 names: 10 worse, 36 better, p=0.000156 | pass, better |

## Voice 0 against step 55,000: reported

| Measure | Base -> new | Result |
| --- | --- | --- |
| Median pitch | 112 Hz -> 111 Hz, -0.06 ± 0.05 semitones | reported |
| UTMOS | 2.500 -> 2.507, +0.007 ± 0.019 | reported |
| Cepstral peak prominence in vowels, dB | 23.363 -> 23.831, +0.469 ± 0.079 | reported |
| Robust spread of the pitch, semitones | 1.936 -> 1.946, +0.010 ± 0.045 | reported |
| Silences of 160 ms or more on a sound, a clip | 0.146 -> 0.082, -0.064 ± 0.052 | reported |
| Long minus short vowels, frames | 5.074 -> 4.953, -0.121 ± 0.105 | reported |
| Doubtful consonants | 5.60% -> 5.11% of 607, 8 worse, 11 better, p=0.648 | reported |
| Doubtful vowels | 1.74% -> 1.41% of 3683, 11 worse, 23 better, p=0.0576 | reported |
| Long `a` at a word end, frames | 12.84 -> 12.92, +0.08 ± 0.17 (186 uses) | reported |
| Last consonant at the clip end, dB | -24.48 -> -23.89, +0.60 ± 0.92 (60 clips) | reported |
| Its second half, dB | -33.30 -> -32.42, +0.88 ± 0.98 (60 clips) | reported |
| Last sound, frames | 12.41 -> 12.32, -0.09 ± 0.17 (171 clips) | reported |
| Its fade, ms | 26.91 -> 27.27, +0.36 ± 1.66 (171 clips) | reported |

## Voice 1 against voice 0: reported

| Measure | Base -> new | Result |
| --- | --- | --- |
| Median pitch | 111 Hz -> 120 Hz, +1.22 ± 0.11 semitones | reported |
| UTMOS | 2.507 -> 2.680, +0.173 ± 0.036 | reported |
| Cepstral peak prominence in vowels, dB | 23.831 -> 23.722, -0.110 ± 0.091 | reported |
| Robust spread of the pitch, semitones | 1.946 -> 2.612, +0.666 ± 0.084 | reported |
| Silences of 160 ms or more on a sound, a clip | 0.082 -> 0.000, -0.082 ± 0.044 | reported |
| Long minus short vowels, frames | 4.953 -> 6.555, +1.602 ± 0.157 | reported |
| Doubtful consonants | 5.11% -> 4.61% of 607, 13 worse, 16 better, p=0.711 | reported |
| Doubtful vowels | 1.41% -> 0.08% of 3683, 1 worse, 50 better, p=4.62e-14 | reported |
| Long `a` at a word end, frames | 12.92 -> 15.08, +2.16 ± 0.23 (186 uses) | reported |
| Last consonant at the clip end, dB | -23.89 -> -25.57, -1.69 ± 1.96 (59 clips) | reported |
| Its second half, dB | -32.36 -> -33.11, -0.75 ± 1.89 (59 clips) | reported |
| Last sound, frames | 12.32 -> 12.32, +0.00 ± 0.30 (171 clips) | reported |
| Its fade, ms | 27.27 -> 12.83, -14.43 ± 3.02 (171 clips) | reported |

## Voice 1 against step 55,000: reported

| Measure | Base -> new | Result |
| --- | --- | --- |
| Median pitch | 112 Hz -> 120 Hz, +1.16 ± 0.12 semitones | reported |
| UTMOS | 2.500 -> 2.680, +0.180 ± 0.035 | reported |
| Cepstral peak prominence in vowels, dB | 23.363 -> 23.722, +0.359 ± 0.112 | reported |
| Robust spread of the pitch, semitones | 1.936 -> 2.612, +0.676 ± 0.081 | reported |
| Silences of 160 ms or more on a sound, a clip | 0.146 -> 0.000, -0.146 ± 0.058 | reported |
| Long minus short vowels, frames | 5.074 -> 6.555, +1.480 ± 0.177 | reported |
| Doubtful consonants | 5.60% -> 4.61% of 607, 13 worse, 19 better, p=0.377 | reported |
| Doubtful vowels | 1.74% -> 0.08% of 3683, 2 worse, 63 better, p=1.16e-16 | reported |
| Long `a` at a word end, frames | 12.84 -> 15.08, +2.23 ± 0.29 (186 uses) | reported |
| Last consonant at the clip end, dB | -24.42 -> -25.57, -1.15 ± 1.92 (59 clips) | reported |
| Its second half, dB | -33.23 -> -33.11, +0.13 ± 1.84 (59 clips) | reported |
| Last sound, frames | 12.41 -> 12.32, -0.09 ± 0.32 (171 clips) | reported |
| Its fade, ms | 26.91 -> 12.83, -14.07 ± 3.29 (171 clips) | reported |

## Voice 1 against its teacher clips, b1 validation: reported

| Measure | Base -> new | Result |
| --- | --- | --- |
| Share of the UTMOS gap to the teacher that voice 1 closes | 2.462 (step 55,000) -> 2.599, teacher 3.130: 20% | reported |
| Median pitch | 123 Hz -> 121 Hz, -0.21 ± 0.38 semitones | reported |
| UTMOS | 3.130 -> 2.599, -0.531 ± 0.065 | reported |
| Cepstral peak prominence in vowels, dB | 20.369 -> 23.827, +3.458 ± 0.233 | reported |
| Robust spread of the pitch, semitones | 2.521 -> 2.673, +0.152 ± 0.191 | reported |
| Silences of 160 ms or more on a sound, a clip | 0.000 -> 0.000, +0.000 ± 0.000 | reported |
| Long minus short vowels, frames | 6.232 -> 6.276, +0.044 ± 0.541 | reported |
| Doubtful consonants | 1.21% -> 4.84% of 248, 9 worse, 0 better, p=0.00391 | reported |
| Doubtful vowels | 0.08% -> 0.08% of 1323, 1 worse, 1 better, p=1 | reported |
| Long `a` at a word end, frames | 15.70 -> 14.82, -0.88 ± 1.06 (50 uses) | reported |
| Last consonant at the clip end, dB | -25.79 -> -25.22, +0.56 ± 3.52 (11 clips) | reported |
| Its second half, dB | -33.57 -> -31.89, +1.68 ± 3.42 (11 clips) | reported |
| Last sound, frames | 12.50 -> 12.31, -0.19 ± 1.21 (42 clips) | reported |
| Its fade, ms | 25.95 -> 11.71, -14.24 ± 7.16 (42 clips) | reported |

## Voice 0 against step 55,000, test: doubtful sounds

| Measure | Base -> new | Result |
| --- | --- | --- |
| Doubtful `s ʃ f θ` | 6.88% -> 6.88% of 538, 10 worse, 10 better, p=1 | reported |
| Doubtful `x ħ sˤ` | 9.09% -> 7.51% of 253, 4 worse, 8 better, p=0.388 | reported |
| Doubtful vowels | 2.36% -> 1.56% of 4492, 16 worse, 52 better, p=1.41e-05 | reported |

## Voice 0 against step 55,000, test: lengths

| Measure | Base -> new | Result |
| --- | --- | --- |
| Long `a` at a word end, frames | 12.90 -> 12.93, +0.02 ± 0.16 (203 uses) | reported |

## Voice 1 against voice 0, test: lengths

| Measure | Base -> new | Result |
| --- | --- | --- |
| Long `a` at a word end, frames | 12.93 -> 14.72, +1.80 ± 0.23 (203 uses) | reported |

## Voice 1 against step 55,000, test: lengths

| Measure | Base -> new | Result |
| --- | --- | --- |
| Long `a` at a word end, frames | 12.90 -> 14.72, +1.82 ± 0.28 (203 uses) | reported |

## Voice 0 against step 55,000, hadith: lengths

| Measure | Base -> new | Result |
| --- | --- | --- |
| Long `a` at a word end, frames | 11.49 -> 11.76, +0.28 ± 0.05 (1419 uses) | reported |
| The last `a` of قالا, frames | 9.95 -> 9.45, -0.50 ± 0.22 (20 uses) | reported |

## Voice 1 against voice 0, hadith: lengths

| Measure | Base -> new | Result |
| --- | --- | --- |
| Long `a` at a word end, frames | 11.76 -> 14.53, +2.77 ± 0.07 (1419 uses) | reported |
| The last `a` of قالا, frames | 9.45 -> 12.30, +2.85 ± 0.21 (20 uses) | reported |

## Voice 1 against step 55,000, hadith: lengths

| Measure | Base -> new | Result |
| --- | --- | --- |
| Long `a` at a word end, frames | 11.49 -> 14.53, +3.04 ± 0.09 (1419 uses) | reported |
| The last `a` of قالا, frames | 9.95 -> 12.30, +2.35 ± 0.21 (20 uses) | reported |

## Voice 0 against step 55,000, names: the names with no related form in the training text

| Measure | Base -> new | Result |
| --- | --- | --- |
| Name words written in another way, no timestamps | 13.7% -> 13.7% of 534 places, +0.0 ± 2.3 points; 285 names: 15 worse, 16 better, p=1 | reported |
| Name words written in another way, timestamps, 300 ms lead | 12.5% -> 13.1% of 534 places, +0.6 ± 2.3 points; 285 names: 16 worse, 14 better, p=0.856 | reported |

## Voice 0 against step 55,000, names: lengths

| Measure | Base -> new | Result |
| --- | --- | --- |
| Long `a` at a word end, frames | 11.00 -> 11.29, +0.29 ± 0.05 (1171 uses) | reported |
| The last `a` of قالا, frames | 10.00 -> 9.36, -0.64 ± 0.18 (28 uses) | reported |

## Voice 1 against voice 0, names: the names with no related form in the training text

| Measure | Base -> new | Result |
| --- | --- | --- |
| Name words written in another way, no timestamps | 13.7% -> 6.4% of 534 places, -7.3 ± 3.2 points; 285 names: 9 worse, 39 better, p=1.52e-05 | reported |
| Name words written in another way, timestamps, 300 ms lead | 13.1% -> 6.6% of 534 places, -6.6 ± 3.0 points; 285 names: 9 worse, 37 better, p=4.06e-05 | reported |

## Voice 1 against voice 0, names: lengths

| Measure | Base -> new | Result |
| --- | --- | --- |
| Long `a` at a word end, frames | 11.29 -> 14.06, +2.77 ± 0.07 (1171 uses) | reported |
| The last `a` of قالا, frames | 9.36 -> 12.11, +2.75 ± 0.16 (28 uses) | reported |

## Voice 1 against step 55,000, names: the names with no related form in the training text

| Measure | Base -> new | Result |
| --- | --- | --- |
| Name words written in another way, no timestamps | 13.7% -> 6.4% of 534 places, -7.3 ± 3.2 points; 285 names: 8 worse, 37 better, p=1.54e-05 | reported |
| Name words written in another way, timestamps, 300 ms lead | 12.5% -> 6.6% of 534 places, -6.0 ± 3.0 points; 285 names: 10 worse, 35 better, p=0.000247 | reported |

## Voice 1 against step 55,000, names: lengths

| Measure | Base -> new | Result |
| --- | --- | --- |
| Long `a` at a word end, frames | 11.00 -> 14.06, +3.05 ± 0.09 (1171 uses) | reported |
| The last `a` of قالا, frames | 10.00 -> 12.11, +2.11 ± 0.18 (28 uses) | reported |

## Voice 1 against its teacher clips, pilot texts

| Measure | Base -> new | Result |
| --- | --- | --- |
| Median pitch | 103 Hz -> 119 Hz, +1.97 ± 0.35 semitones | reported |
| UTMOS | 3.339 -> 2.877, -0.462 ± 0.040 | reported |
| Cepstral peak prominence in vowels, dB | 19.892 -> 23.987, +4.095 ± 0.278 | reported |
| Robust spread of the pitch, semitones | 1.811 -> 2.207, +0.396 ± 0.174 | reported |
| Silences of 160 ms or more on a sound, a clip | 0.127 -> 0.000, -0.127 ± 0.096 | reported |
| Long minus short vowels, frames | 5.502 -> 6.827, +1.325 ± 0.422 | reported |
| Doubtful consonants | 3.68% -> 11.61% of 353, 30 worse, 2 better, p=2.46e-07 | reported |
| Doubtful vowels | 1.10% -> 0.06% of 1548, 1 worse, 17 better, p=0.000145 | reported |
| Long `a` at a word end, frames | 12.83 -> 14.10, +1.27 ± 1.25 (92 uses) | reported |
| Last consonant at the clip end, dB | -20.50 -> -23.31, -2.80 ± 1.62 (5 clips) | reported |
| Its second half, dB | -29.83 -> -31.67, -1.84 ± 2.29 (5 clips) | reported |
| Last sound, frames | 12.52 -> 14.80, +2.28 ± 0.71 (79 clips) | reported |
| Its fade, ms | 26.15 -> 9.63, -16.52 ± 4.88 (79 clips) | reported |
| WER, no timestamps | 2.19% -> 3.04%, +0.84 ± 1.36 points | reported |
| WER, timestamps, 300 ms lead | 1.85% -> 2.53%, +0.67 ± 1.55 points | reported |
| CER, no timestamps | 0.49% -> 0.73%, +0.24 ± 0.37 points | reported |
| CER, timestamps, 300 ms lead | 0.42% -> 0.59%, +0.17 ± 0.43 points | reported |
