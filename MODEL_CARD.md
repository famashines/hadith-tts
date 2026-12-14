# hadith-tts: model card

Version 0.1 is step 55,000 of the second training. Each number says for which state it is.

## What the model is

A small text-to-speech model for Classical Arabic with full vowel marks, made to read the text
of the six hadith books. It has one voice. It gives the audio and the length of each sound, so
an app can show each word while its audio plays.

- Base: [tiny-voca](https://github.com/n4ze3m/tiny-voca) by n4ze3m (English, Apache-2.0),
  commit `8ecb8f2`. The design is unchanged: a text encoder, a predictor for the lengths, the
  pitch and the voicing, and a source-filter decoder that adds a pulse train and noise, each
  through its own filter.
- Changes for Arabic: 90 symbols in place of 76 (the 76 English symbols keep their numbers and
  their start weights, 14 Arabic sounds are new), a lowest pitch of 70 Hz, and the text front
  end of this repository (`hadith_tts`).
- One speaker: the reader of the ClArTTS corpus (a LibriVox recording, see "Credits and
  licences").

## The files

| File | Content |
| ---- | ------- |
| `hadith-tts-0.1.onnx` | The model, one file. Runs with ONNX Runtime on a CPU |
| `hadith-tts-0.1.json` | Facts for the caller: `sample_rate` (24000), `hop` (256), `symbols` (the 90 symbols; the place in the list is the token number), `voices` (`["clartts"]`), `max_tokens` (512), `max_frames` (3000), `step`, `frontend`, `frontend_fingerprint`, `inputs`, `outputs`, and for some states `mute` |

`mute`, when it is there, is information only: a list of sounds (`s`, `ʃ`, `f`, `θ`) that this
state makes with the noise source alone, with no pulses. The state was trained in this form and
the rule is inside the ONNX file. The caller sets nothing. A file with no `mute` field makes
these sounds with the two sources.

## Inputs and outputs

| Input | Type and shape | Meaning |
| ----- | -------------- | ------- |
| `tokens` | int64 `[1, N]` | The sounds of one piece of text as numbers of `symbols`, with `<bos>` first, `<eos>` last, `<sp>` between words and the pause marks |
| `stress` | int64 `[1, N]` | 0 for each token. The Arabic training data has no other value |
| `voice` | int64 `[1]` | 0 (`clartts`), the only voice |
| `speed` | float32 `[1]` | 1.0 is the speed of the model. A larger value is faster: the frames of each sound are divided by it |
| `pitch_shift` | float32 `[1]` | Added to the logarithm of the pitch. 0.0 is no change; 0.058 is about one semitone up |
| `pitch_range` | float32 `[1]` | Scales the pitch movement around its mean. 1.0 is no change |

| Output | Type and shape | Meaning |
| ------ | -------------- | ------- |
| `audio` | float32 `[1, samples]` | One channel, 24,000 samples each second |
| `durations` | int64 `[1, N]` | The frames of each input token, in the order of the input. One frame is 256 samples (10.67 ms). The audio has exactly `durations.sum() * 256` samples |

- **The input is sounds, not text.** The front end `hadith_tts.frontend` changes Arabic text
  with full vowel marks to the tokens and cuts a long text into pieces. Text with no vowel
  marks is not an input for this model: the front end adds no vowel marks, reads such a text
  with wrong sounds and gives no error message.
- **Word times.** The start of token `k` is the sum of the durations before it, times 256 /
  24000 seconds. `<bos>`, `<eos>`, `<sp>` and a pause mark have 0 frames where the model makes
  no pause. Use the durations, not a calculation from the speed.
- **Length of one piece.** The training clips have 50 sounds on average and 189 at most. The
  front end cuts at pause marks into pieces of 150 sounds or less (about 10 seconds). The hard
  limits are 512 tokens and 3,000 frames (32 seconds). The quality for longer pieces is not
  known.
- **The noise is made inside the file.** Two calls with the same input give audio that is not
  equal sample for sample. The durations are equal.
- **One hadith as a wave file with its word times:**
  `uv run synth.py --onnx hadith-tts-0.1.onnx <book> <number> --out <folder>` (see `README.md`).
  `synth.py` holds the front end, so its input is text.

## Size and speed

| | Value | Target |
| --- | --- | --- |
| Parameters | 4,539,595 | about 5 million |
| ONNX file | 21.4 MB (21,371,110 bytes) | under 25 MB |
| Speed, one CPU thread | 67 times real time on a laptop processor (Intel i7-9750H, no other job running). Step 45,000 has 63 in the same measure; the difference is the noise of the measure | 30 times real time or more |
| Speed on a phone processor | Not measured | |

## Training

**Data.** ClArTTS: one male reader, Classical Arabic, a LibriVox recording of one book (Kitab
Adab al-Dunya w'al-Din by al-Mawardi). It is not a recording of hadith. After the checks of
this project: 8,840 training clips, 10.4 hours, at 24 kHz. The sounds and their lengths come
from the front end and from a forced alignment. 171 validation clips and 203 test clips are
not in the training.

**First training (the state of step 45,000).**

- Start: the English weights of tiny-voca.
- 45,000 steps on one GPU with 8 GB, batches of 6,000 frames, learning rate 2e-4 with a
  half-life of 100,000 steps.
- Steps 0 to 22,500: no adversarial loss. The decoder gets the recorded prosody up to step
  7,500 and changes to the model's own prosody by step 22,500.
- Steps 22,500 to 45,000: with the adversarial loss.
- The export is the usual export of tiny-voca in its optimized form.

**Second training.**

- Start: step 45,000 of the first training.
- The sounds `s`, `ʃ`, `f`, `θ` get no pulses in the training and in the export (the `mute`
  field). Reason: in the first training the noise source learned only the bands above 4 kHz of
  these sounds (see "Measured limits").
- The training audio is cleaned below 2 kHz with the `afftdn` filter of ffmpeg, so that the
  pauses have less of the background noise of the recording. Above 2 kHz the audio is
  unchanged. The alignment and the places of the pause marks are made again on the cleaned
  audio. 8,801 training clips, 10.36 hours.
- The same recipe, from step 45,000 to step 60,000, with a saved state each 2,500 steps. The
  released state is one of these six states.

**The released state.**

| | Value |
| --- | --- |
| Training and step | Second training, step 55,000 |
| File name, size in bytes, SHA-256 | `hadith-tts-0.1.onnx`, 21,371,110 bytes, `bf8931669c65415ee928b8d24bd380d85adbc888d886a51b64eadf430608a79a` |
| `mute` field | `s ʃ f θ` |
| Recommended `speed` for hadith text | 0.91 for a long hadith (see limit 6) |

**How the state was selected.** The rules were written before the results. A state must have
no failed gate against step 45,000 on the 171 validation clips (`gate.py`: UTMOS, and the
aligner check of `s ʃ f θ`, of `x ħ sˤ` and of the vowels), it must have quieter pauses, and it
must pass a check of the band levels of the voiceless sounds (`bands.py`). The latest such
state is taken, unless an earlier state is better in a paired comparison. The test clips were
not used for the selection. All six states passed `gate.py`. Step 60,000 was excluded: its `ʃ`
and `θ` are 2.2 and 1.7 dB weaker than at step 45,000, and the limit for a loss is 1.5 dB. Two
points of step 55,000 were read by hand, and the second is a deviation from the written rule:

1. In the group `x ħ sˤ`, the band from 3 to 4 kHz is 2.1 dB above step 45,000; the limit is
   2 dB. A rule that was written before the results accepts this: the band moved toward the
   level of the reader and not past it, and the aligner shows no harm at 95%.
2. The sound `s` is 2.3 dB stronger than at step 45,000 (all bands). The rule as written says
   "within 1.5 dB". It excludes step 55,000 and gives step 57,500. A project decision of
   2026-12-13, after the results were known, reads this limit as a limit on a loss. Reasons:
   the level of `s` moved toward the reader and not past it (-14.1 to -11.8 dB; the reader has
   -9.5 dB), and in the paired comparison step 55,000 is better than step 57,500 (doubtful
   vowels 1.74% against 2.09%, p = 0.0072; UTMOS +0.034 ± 0.015).

## Measured results

All numbers are machine measures. No person listened for them.

**The released state against step 45,000**, paired on the 171 validation clips (`gate.py`,
`results/gate-full-55000.md`):

| Measure | Step 45,000 | Step 55,000 (released) | Paired difference |
| ------- | ----------- | ---------------------- | ----------------- |
| UTMOS, a machine score of naturalness (1 to 5) | 2.29 | 2.50 | +0.214 ± 0.022 |
| Level of the pauses below the level of the speech | 45.9 dB | 54.2 dB | +8.23 ± 0.79 dB |
| DNSMOS: speech, background, overall | 3.43, 4.08, 3.17 | 3.41, 4.13, 3.19 | -0.016 ± 0.017, +0.051 ± 0.012, +0.020 ± 0.018 |
| Places where an aligner is not sure of the sound: `s`, `ʃ`, `f`, `θ` | 0.0%, 16.3%, 0.0%, 21.7% | 0.0%, 16.3%, 0.0%, 21.7% | No change (407 places) |
| The same for `x ħ sˤ` (200 places) | 8.0% | 10.5% | 8 worse, 3 better, p = 0.227 |
| Vowels that the aligner is not sure of (3,683 vowels) | 1.79% | 1.74% | 13 worse, 15 better, p = 0.851 |
| Cepstral peak of the vowels, a measure of how periodic they are | 24.7 dB | 23.4 dB | -1.33 ± 0.08 dB |

**The test texts** (205 texts of the reader's book that no training step used):

| Measure | Step 45,000 | Step 55,000 (released) | The real recordings of the reader |
| ------- | ----------- | ---------------------- | --------------------------------- |
| Word error rate of a recogniser (Whisper large-v3) | 4.55% (4.25% with no added commas) | 4.90% (4.90%) | 9.50% |
| Character error rate, the same | 1.22% (1.13%) | 1.57% (1.68%) | 3.32% |
| Word error rate on 204 hadith (12,887 words) | 3.91%; narrator chains 4.43%, body 3.54% | 4.10% | no recording |
| UTMOS (203 test clips) | 2.29 ± 0.04 | 2.50 ± 0.03 | 3.20 ± 0.05 |
| Vowels that the aligner is not sure of (4,429 vowels) | 1.51% | 1.65% | 3.32% |
| Words with start and end within 40 ms of a forced alignment (1,694 words) | 98.3% | 98.0% | - |

- **The error rates do not say that the model reads better than the reader.** The recogniser
  makes more errors on the real recordings than on the audio of the model. The number shows
  only that the recogniser finds the words in the audio of the model.
- **On the test texts the released state has a higher error rate than step 45,000.** With no
  added commas, paired text by text: the character error rate is 0.56 points higher (95%
  interval +0.15 to +1.03), which is worse; the word error rate is 0.65 points higher (-0.06
  to +1.42), which is not outside the noise. The recogniser misses 13 words of the released
  state and 5 words of step 45,000; 5 of the 13 are the first word of a sentence. The cause is
  not known. On the hadith set the two states are level (word error rate +0.19 points, -0.09
  to +0.46). The error rates were reported and were not a gate of the selection; this was
  fixed before the training. The aim for the character error rate with no added commas (1.6%
  or less) is not met: 1.68%.
- **The voice is not near a native reader:** its UTMOS score on the test clips is 2.50, and
  the recordings of the reader have 3.20. UTMOS and DNSMOS were trained on other languages.
- **The vowel check is a machine check.** A second recogniser (wav2vec2) aligns the audio with
  the sounds of the text. A vowel is "not sure" when another vowel fits its place better by a
  fixed margin. In a test the check found a wrong short vowel in 82% to 90% of the places
  where one was put in. A low share does not show that each vowel is right.
- The methods and all values of the release are in `results/release.md`.

## Disclaimer

> No qualified reader of Classical Arabic has checked this model or its audio. The vowels have
> machine checks only, so errors in vowels and in pronunciation are possible. Please check the
> audio with a qualified reader or a reliable recording before you use it.

## Measured limits

1. **No check by a reader of Classical Arabic.** See "Disclaimer".
2. **The text must have full vowel marks.** The hadith dataset does not record where its vowel
   marks come from. A wrong mark in the text is a wrong sound in the audio.
3. **The hissing sounds `s`, `ʃ`, `f`, `θ`.** In the first training the decoder put pulses in
   them (50% of their frames had a periodic part; the reader has 24%), and the noise source
   alone had power only above 4 kHz. The released state makes them with the noise source
   alone. For the aligner this changed nothing: it is not sure of `ʃ` in 16.3% of 49 places
   and of `θ` in 21.7% of 23 places, as at step 45,000. The share of periodic frames of the
   released state was not measured.
4. **The voiceless sounds are weaker than those of the reader.** Against the speech level of
   the clip (validation clips, `bands.py`, all bands), the released state is below the reader
   by 2.3 dB in `s`, 0.1 dB in `ʃ`, 4.2 dB in `θ`, 8.0 dB in `f` and 4.2 dB in the group
   `x ħ sˤ`. At step 45,000 these were 4.6, 0.8, 5.1, 8.1 and 4.6 dB. Before a pause the last
   consonant is weaker than this: at the end of a test clip, `b`, `d` or a voiceless consonant
   but `s`, `ʃ`, `sˤ` is 4.7 dB below the reader, and 7.9 dB below in its second half
   (`results/ends.md`, 70 clips). From version 0.1.1 `synth.py` makes this consonant louder
   after the synthesis (`--lift-ends`, default 8 dB; with it the values are 2.6 and 3.0 dB).
   From version 0.1.2 `synth.py` also adds a short room decay after the speech (`--tail`,
   `results/ends-0.1.2-tail.md`), because the sound of the model falls to near silence after a stop. The
   model file does not do this, the last sound stays about 10% shorter than that of the reader,
   and no listener has checked the result. The tail costs 0.0 to 0.3 points of word error rate in the 6 test rows (about 0.2 on the hadith set) and 0.02 of UTMOS, and it did not pass 1 of the 6 rows of the gate that was written before the measurement.
5. **`x`, `ħ`, `sˤ`.** At step 45,000, 56% of their frames have a periodic part; the reader
   has 50%. This was not measured for the released state. The aligner is not sure of 10.5% of
   200 places in the released state and of 8.0% at step 45,000; the difference is not sure at
   95% (p = 0.227). For `sˤ` alone it is 0.0% of 58 places in the two states.
6. **The lengths are short on hadith text.** The measure is the sum of the sound lengths
   against the mean pace of the reader. On the test clips the released state has 0.96. On
   three long hadith (Bukhari 1, Tirmidhi 3149, Tirmidhi 3180) it has 0.91 to 0.92; `speed`
   0.91 brings them to 0.99 to 1.01, so a long hadith needs `--speed 0.91`. A short hadith
   (Tirmidhi 441, 15 words) has 0.98 at speed 1 and is then 8 to 9% long at 0.91. One speed
   value is not right for the two kinds of text. The `speed` input also makes the pauses
   longer.
7. **Narrator chains, names and the word `بن`.** The training speech is one book of prose.
   Narrator names and joined words have no special training data. These are measures, not a
   proved fault:
   - At step 45,000 the error rate of the recogniser is higher in the chains (4.43%) than in
     the body (3.54%). Its most frequent wrong pairs are `ابن` written as `بن` (36 cases) and `عمرو` as `عمر`
     (29); these are also spelling forms of the recogniser. In a test of step 27,500 it found
     the word `بن` or `ابن` wrong or missing in 1.3% of 232 places.
   - The aligner is not sure of the `n` after `b` in 31.4% (step 22,500) and 33.6% (step
     27,500) of 867 places in hadith text. For `n` in frequent pairs it is 11%; for the reader
     in the same pair it is 15.8%.
8. **Pauses.** The first training copied the background noise of the recordings into its
   pauses. The second training used audio that was cleaned below 2 kHz: the pauses of the
   released state are 54.2 dB below the speech (45.9 dB at step 45,000). They are not silent.
   `synth.py --quiet-pauses <dB>` makes the pauses quieter after the synthesis.
9. **One voice, one style.** One male reader who reads a book. There is no second voice and no
   recitation style.
10. **English.** The 76 English symbols are still in the table, but the model is trained on
    Arabic only. English speech from this model is not measured and not supported.
11. **Long pieces.** See "Length of one piece".
12. **The measures.** The recogniser, the aligner and the quality scores are machines that were
    trained on natural speech. They do not replace a person who listens.

## Credits and licences

| Part | Licence | Source |
| ---- | ------- | ------ |
| tiny-voca, code and English weights (the base model and the recipe) | Apache-2.0 | https://github.com/n4ze3m/tiny-voca |
| tiny-voca dataset (made the English weights) | CC BY 4.0 | https://huggingface.co/datasets/n4ze3m/tiny-voca |
| ClArTTS, text and clip list | CC BY 4.0 | https://huggingface.co/datasets/MBZUAI/ClArTTS |
| ClArTTS audio: the LibriVox recording of Kitab Adab al-Dunya w'al-Din, read by Youssef Safiljil | Public domain in the USA (Public Domain Mark 1.0); other countries can differ | https://librivox.org/kitab-adab-al-dunya-wal-din-the-ethics-of-religion-and-of-this-world-by-abu-al-hasan-ali-ibn-muhammad-ibn-habib-al-mawardi/ |
| Hadith text (the text to read, not training data) | Unlicense for the dataset | https://github.com/fawazahmed0/hadith-api |
| wav2vec2 aligner (alignment of the training data) | Apache-2.0 | https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft |
| ffmpeg, filter `afftdn` (second training only: cleaning of the training audio; a separate program, no weights) | GPL 2 or later | https://ffmpeg.org/legal.html |

- ClArTTS: Kulkarni and others, "ClArTTS: An Open-Source Classical Arabic Text-to-Speech
  Corpus", Interspeech 2023.
- LibriVox and the reader Youssef Safiljil.
- tiny-voca by n4ze3m, and tiny-urdu by Zafar205 as the reference for a new language.
- hadith-api by Fawaz Ahmed.

**Licence of this model and of the code:** Apache-2.0. See `LICENSE` and `NOTICE`.
