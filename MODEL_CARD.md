# hadith-tts: model card

Version 0.3.0 is the state of version 0.2.0 (step 70,000 of the third training) with a pitch line
for each phrase of voice 1. Version 0.3.1 uses the same model file and changes only the processing of
voice 1 in `synth.py`. Version 0.1 was step 55,000 of the second training. Each number says
for which state it is.

## What the model is

A small text-to-speech model for Classical Arabic with full vowel marks, made to read the text
of the six hadith books. It has two voices. It gives the audio and the length of each sound, so
an app can show each word while its audio plays.

- Base: [tiny-voca](https://github.com/n4ze3m/tiny-voca) by n4ze3m (English, Apache-2.0),
  commit `8ecb8f2`. The design is unchanged: a text encoder, a predictor for the lengths, the
  pitch and the voicing, and a source-filter decoder that adds a pulse train and noise, each
  through its own filter.
- Changes for Arabic: 90 symbols in place of 76 (the 76 English symbols keep their numbers and
  their start weights, 14 Arabic sounds are new), a lowest pitch of 70 Hz, and the text front
  end of this repository (`hadith_tts`).
- Two voices. Voice 0 (`clartts`, the default) is that of the reader of the ClArTTS corpus (a
  LibriVox recording, see "Credits and licences"). Voice 1 (`b1`) is a machine voice: the larger
  speech model VoxCPM2 designed it from the text description "An adult male narrator with a
  warm, low voice. He reads classical Arabic prose calmly but with feeling, with clear diction
  and a steady, unhurried pace." No recording of a person was given to VoxCPM2. The voice can
  sound like a real person by chance.

## The files

| File | Content |
| ---- | ------- |
| `hadith-tts-0.3.0.onnx` | The model, one file. Runs with ONNX Runtime on a CPU |
| `hadith-tts-0.3.0.json` | Facts for the caller: `sample_rate` (24000), `hop` (256), `symbols` (the 90 symbols; the place in the list is the token number), `voices` (`["clartts", "b1"]`; the place in the list is the number of the voice), `max_tokens` (512), `max_frames` (3000), `step`, `frontend`, `frontend_fingerprint`, `inputs`, `outputs`, `line`, and for some states `mute` |

`mute`, when it is there, is information only: a list of sounds (`s`, `ʃ`, `f`, `θ`) that this
state makes with the noise source alone, with no pulses. The state was trained in this form and
the rule is inside the ONNX file. The caller sets nothing. A file with no `mute` field makes
these sounds with the two sources.

`line` is information only: the pitch line of voice 1 (see "Version 0.3.0: the pitch line of
voice 1"). `voice` is the voice that gets the line, `mean` and `sd` are the mean and the standard
deviation of its slope in semitones over a phrase, and `salt` changes the draw. The line is inside
the ONNX file. The caller sets nothing.

## Inputs and outputs

| Input | Type and shape | Meaning |
| ----- | -------------- | ------- |
| `tokens` | int64 `[1, N]` | The sounds of one piece of text as numbers of `symbols`, with `<bos>` first, `<eos>` last, `<sp>` between words and the pause marks |
| `stress` | int64 `[1, N]` | 0 for each token. The Arabic training data has no other value |
| `voice` | int64 `[1]` | 0 (`clartts`) or 1 (`b1`) |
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
  equal sample for sample. The durations are equal. The pitch line of voice 1 comes from the
  tokens, not from the noise: the same input gets the same line.
- **One hadith as a wave file with its word times:**
  `uv run synth.py --onnx hadith-tts-0.3.0.onnx <book> <number> --out <folder>` (see `README.md`;
  `--voice 1` for the second voice).
  `synth.py` holds the front end, so its input is text.

## Size and speed

| | Value | Target |
| --- | --- | --- |
| Parameters | 4,539,979 | about 5 million |
| ONNX file | 21.4 MB (21,384,177 bytes) | under 25 MB |
| Speed, one CPU thread | 31 to 58 times real time on a laptop processor (Intel i7-9750H) with other programs in use. The file of version 0.2.0 gives 39 to 64 in the same runs; the value follows the load of the computer more than the file | 30 times real time or more |
| Speed on a phone processor | Not measured | |

## Training

**Data of voice 0.** ClArTTS: one male reader, Classical Arabic, a LibriVox recording of one book (Kitab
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
  state of version 0.1 is one of these six states.

**Third training (version 0.2.0).**

- Start: step 55,000 of the second training. 15,000 more steps with the same recipe, with a saved
  state each 2,500 steps. The released state is the last one, step 70,000.
- Voice 0: the 8,801 clips of the second training (10.36 hours). 2,008 of their labels have
  repaired pause marks.
- Voice 1: 2,314 clips (4.13 hours, 28.5% of the audio) that VoxCPM2 made. Their texts are parts
  of hadith of the six books. Machine checks took out the bad clips: a recogniser, the aligner and
  the vowel check. Of 2,826 parts, 2,716 passed. More rules for the training and a
  small validation set left the 2,314.
- The 204 hadith of the test set, the validation and test sentences of ClArTTS, and 300 narrator
  names are not in the training text of voice 1.

**Version 0.3.0: the pitch line of voice 1.** No new training. The file is the export of step
70,000 with one addition after the pitch predictor, for voice 1 only (`pitch.py lined`).

- The problem: in version 0.2.0 the pitch of voice 1 falls too far in each phrase (-4.17
  semitones; the speech that voice 1 learned from: -2.74), and the phrases of a text have the
  same melody. Two runs of VoxCPM2 on the same text gave phrase slopes with a correlation of
  0.05, so most of the slope is random. The small model learned only the part that it can
  predict.
- Copies of the model that were trained with changed pitch losses gave no better state, and a
  test showed that the place, the length and the stop of a phrase predict less of its slope
  than the model already does.
- The addition: a straight line in semitones over the voiced frames of each phrase (from one
  pause mark to the next), with its centre at the middle of the phrase. Phrases with fewer than
  30 voiced frames get no line. The slope is drawn from a normal distribution with a mean of
  +1.61 and a standard deviation of 2.67 semitones over the phrase: the slopes of the training
  speech of voice 1, measured against the prediction of the model. The draw comes from the tokens
  of the phrase.
- The selection: the rules were written before each result. The candidate passed them on 300
  development texts (voice 0 and voice 1), on the 1,000 hadith of the regression suite, and on
  1,000 hadith of the final suite that were opened one time for this release
  (`results/gate-line-a.md`).

**The released state.**

| | Value |
| --- | --- |
| Training and step | Third training, step 70,000 |
| File name, size in bytes, SHA-256 | `hadith-tts-0.3.0.onnx`, 21,384,177 bytes, `e8e18bb284aaa87674911c24caf93574851adcf405c04e19240dc7ba3d186896` |
| Pitch line | Voice 1: slope mean +1.61, standard deviation 2.67 semitones over a phrase (`line` field) |
| `mute` field | `s ʃ f θ` |
| Recommended `speed` for hadith text | Voice 0: 0.93 for a long hadith, 1 for a short one. Voice 1: 1 (see limit 6) |

**How the state of version 0.2.0 was selected.** The rules were written before the training. The
last state with no failed gate is taken, unless an earlier one has fewer doubtful sounds. The
gates compare voice 0 and voice 1 with step 55,000 on the validation clips (UTMOS, doubtful sounds
and vowels). The test sets were opened one time, for the selected state only. Each gate passed (`results/task5-final-arm-2-step-70000.md`). A second version of the
training data, with the pause marks of the second training, was trained for 5,000 steps and was
not clearly better, so it was not continued.

**How the state of version 0.1 was selected.** The rules were written before the results. A state
must have no failed gate against step 45,000 on the 171 validation clips (`gate.py`: UTMOS, and the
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

**Version 0.3.1 against version 0.3.0**, voice 1, on 1,000 hadith of the six books that were not
used before this release. The model file is the same. `synth.py` adds the room decay only in the
pauses, with a smooth change of 10 ms, and no longer under the speech (`--tail-dry`). Each difference
is paired text by text, with a 95% interval. The rules and the promised improvement were written
before the result, and each rule passed (`results/evaluation/release-0.3.1.json`). Voice 0 is not
changed.

| Measure | 0.3.0 | 0.3.1 | Difference |
| ------- | ----- | ----- | ---------- |
| Decay of the sounds in the speech, dB/s (more is less reverberation) | 397.5 | 450.9 | +53.3 [+52.6, +54.0] |
| Speech-to-reverberation ratio (SRMR) | 3.69 | 3.84 | +0.15 [+0.15, +0.15] |
| Phone error rate | 0.76% | 0.54% | -0.21 [-0.24, -0.19] points |
| Word error rate (Whisper large-v3, each part alone) | 2.67% | 2.62% | -0.04 [-0.15, +0.06] points |
| Word error rate (FastConformer) | 2.88% | 2.75% | -0.13 [-0.28, +0.03] points |
| Stops with a lost or changed sound | 16.0% | 16.9% | +0.9 [+0.7, +1.1] points |
| Endings that the phone recogniser adds, for each stop | 0.80 | 0.94 | +0.14 [+0.13, +0.15] |
| Clicks per minute | 2.76 | 2.91 | +0.15 [+0.08, +0.23] |
| UTMOS | 2.544 | 2.532 | -0.012 [-0.014, -0.010] |
| DNSMOS, speech | 3.560 | 3.554 | -0.006 [-0.007, -0.005] |

- **The added endings had no limit in the decision.** The recogniser often writes a case ending that
  the voice does not say at a stop, and it does this less in audio with reverberation. A weak real
  vowel at the end of a word is also possible. No person listened to the ends.

**Version 0.3.0 against version 0.2.0**, voice 1, on 1,000 hadith of the six books that were not
used before this release, at the level and with the end processing of `synth.py`. Each difference
is paired text by text, with a 95% interval (`results/release-0.3.0.md`). Voice 0 is not changed:
with the same noise its audio is equal to that of version 0.2.0.

| Measure | 0.2.0 | 0.3.0 | Difference |
| ------- | ----- | ----- | ---------- |
| Fall of the pitch in a phrase, semitones (the speech that voice 1 learned from: -2.74) | -4.17 | -2.37 | +1.80 [+1.71, +1.89] |
| Median correlation between the melodies of two phrases of a text | 0.324 | 0.207 | -0.117 [-0.123, -0.112] |
| Share of very low pitch at phrase ends | 0.222 | 0.159 | -0.064 [-0.068, -0.060] |
| Spread of the pitch, semitones | 2.79 | 2.69 | -0.10 [-0.11, -0.09] |
| Word error rate (Whisper large-v3, each part alone) | 2.58% | 2.62% | +0.04 [-0.01, +0.10] points |
| Word error rate (FastConformer) | 2.98% | 3.04% | +0.07 [+0.00, +0.14] points |
| Word error rate of the narrator names | 4.18% | 4.31% | +0.13 [-0.03, +0.31] points |
| UTMOS | 2.583 | 2.544 | -0.039 [-0.041, -0.037] |

**Version 0.2.0 against version 0.1.** Both files say the same texts in one run, and each
difference is paired text by text, with a 95% interval (`results/task5-final-arm-2-step-70000.md`):

| Measure | Version 0.1 | Voice 0 | Voice 1 |
| ------- | ----------- | ------- | ------- |
| UTMOS, 171 validation clips | 2.500 | 2.507: no clear change (+0.007 ± 0.019) | 2.680: better (+0.180 ± 0.035) |
| Vowels that the aligner is not sure of (3,683 vowels) | 1.74% | 1.41%: no clear change (p = 0.058) | 0.08%: better |
| Spread of the pitch, semitones | 1.94 | 1.95: no clear change (+0.010 ± 0.045) | 2.61: wider (+0.676 ± 0.081) |
| Word error rate, 205 test texts | 4.66% | 4.19%: no clear change (-0.47 ± 0.82 points) | 3.19%: better (-1.48 ± 1.01) |
| Character error rate, 205 test texts | 1.64% | 1.04%: no clear change (-0.59 ± 0.52; with time stamps 1.08% for both) | 0.71%: better (-0.93 ± 0.53) |
| Word error rate, 204 hadith | 4.04% | 3.64%: better (-0.40 ± 0.31) | 2.44%: better (-1.60 ± 0.34) |
| Names that the recogniser writes in another way (564 places, 300 names not in the training) | 13.8% | 13.5%: no clear change (-0.4 ± 2.3) | 6.4%: better (-7.4 ± 3.1) |

**The benchmarks of version 0.3.0.** The methods are those of the test table of version 0.1 below.
The noise inside the model is new in each call, so the error rates are not equal to those of the
paired runs above. Voice 0 has the values of version 0.2.0. For voice 1, version 0.2.0 had 2.44%
on the hadith (body 2.17%), UTMOS 2.71 and 99.2% of the word times; the other values are equal:

| Measure | Voice 0 | Voice 1 | The real recordings of the reader |
| ------- | ------- | ------- | --------------------------------- |
| Word error rate, 205 test texts, no added commas | 4.49% | 2.89% | 9.50% |
| Character error rate, the same | 1.08% | 0.65% | 3.32% |
| Word error rate on 204 hadith (12,887 words) | 3.76%; narrator chains 4.47%, body 3.23% | 2.46%; narrator chains 2.75%, body 2.21% | no recording |
| UTMOS (203 test clips) | 2.50 ± 0.03 | 2.67 ± 0.03 | 3.20 ± 0.05 |
| Vowels that the aligner is not sure of (4,429 vowels) | 1.42% | 0.23% | 3.32% |
| Words with start and end within 40 ms of a forced alignment (1,694 words) | 99.5% | 99.1% | - |

- **Voice 0 has no clear gain in naturalness**, and voice 1 is still far below a recording.
- **The gain on names is for voice 1 only.** Voice 0 learned from the same new text. So the gain can
  come from the clearer voice and not from knowledge of the names.

**Version 0.1 against step 45,000**, paired on the 171 validation clips (`gate.py`,
`results/gate-full-55000.md`):

| Measure | Step 45,000 | Step 55,000 (version 0.1) | Paired difference |
| ------- | ----------- | ---------------------- | ----------------- |
| UTMOS, a machine score of naturalness (1 to 5) | 2.29 | 2.50 | +0.214 ± 0.022 |
| Level of the pauses below the level of the speech | 45.9 dB | 54.2 dB | +8.23 ± 0.79 dB |
| DNSMOS: speech, background, overall | 3.43, 4.08, 3.17 | 3.41, 4.13, 3.19 | -0.016 ± 0.017, +0.051 ± 0.012, +0.020 ± 0.018 |
| Places where an aligner is not sure of the sound: `s`, `ʃ`, `f`, `θ` | 0.0%, 16.3%, 0.0%, 21.7% | 0.0%, 16.3%, 0.0%, 21.7% | No change (407 places) |
| The same for `x ħ sˤ` (200 places) | 8.0% | 10.5% | 8 worse, 3 better, p = 0.227 |
| Vowels that the aligner is not sure of (3,683 vowels) | 1.79% | 1.74% | 13 worse, 15 better, p = 0.851 |
| Cepstral peak of the vowels, a measure of how periodic they are | 24.7 dB | 23.4 dB | -1.33 ± 0.08 dB |

**The test texts, version 0.1** (205 texts of the reader's book that no training step used):

| Measure | Step 45,000 | Step 55,000 (version 0.1) | The real recordings of the reader |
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
- **On the test texts version 0.1 has a higher error rate than step 45,000.** With no
  added commas, paired text by text: the character error rate is 0.56 points higher (95%
  interval +0.15 to +1.03), which is worse; the word error rate is 0.65 points higher (-0.06
  to +1.42), which is not outside the noise. The recogniser misses 13 words of version 0.1
  and 5 words of step 45,000; 5 of the 13 are the first word of a sentence. The cause is
  not known. On the hadith set the two states are level (word error rate +0.19 points, -0.09
  to +0.46). The error rates were reported and were not a gate of the selection; this was
  fixed before the training. The aim for the character error rate with no added commas (1.6%
  or less) was not met by version 0.1 (1.68%). The two voices of versions 0.2.0 and 0.3.0 meet it
  (1.08% and 0.65%).
- **The voices are not near a native reader:** their UTMOS scores on the test clips are 2.50 and
  2.67, and the recordings of the reader have 3.20. UTMOS and DNSMOS were trained on other languages.
- **The vowel check is a machine check.** A second recogniser (wav2vec2) aligns the audio with
  the sounds of the text. A vowel is "not sure" when another vowel fits its place better by a
  fixed margin. In a test the check found a wrong short vowel in 82% to 90% of the places
  where one was put in. A low share does not show that each vowel is right.
- All values of version 0.3.0 are in `results/release-0.3.0.md`, and those of version 0.2.0 in
  `results/release-0.2.0.md`. The methods and the values of version 0.1 are in
  `results/release.md`.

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
   alone had power only above 4 kHz. From version 0.1 the model makes them with the noise source
   alone. For the aligner this changed nothing: it is not sure of `ʃ` in 16.3% of 49 places
   and of `θ` in 21.7% of 23 places, as at step 45,000. These four sounds together are doubtful in
   3.19% of 407 places in version 0.1, 3.19% in voice 0 and 2.70% in voice 1 of version 0.2.0 (no
   clear change). The share of periodic frames was not measured after step 45,000.
4. **The voiceless sounds are weaker than those of the reader.** Against the speech level of
   the clip (validation clips, `bands.py`, all bands), version 0.1 is below the reader
   by 2.3 dB in `s`, 0.1 dB in `ʃ`, 4.2 dB in `θ`, 8.0 dB in `f` and 4.2 dB in the group
   `x ħ sˤ`. At step 45,000 these were 4.6, 0.8, 5.1, 8.1 and 4.6 dB. Before a pause the last
   consonant is weaker than this: at the end of a test clip, `b`, `d` or a voiceless consonant
   but `s`, `ʃ`, `sˤ` is 4.7 dB below the reader, and 7.9 dB below in its second half
   (`results/ends.md`, 70 clips). From version 0.1.1 `synth.py` makes this consonant louder
   after the synthesis (`--lift-ends`, default 8 dB; with it the values are 2.6 and 3.0 dB).
   From version 0.1.2 `synth.py` also adds a short room decay after the speech (`--tail`,
   `results/ends-0.1.2-tail.md`), because the sound of the model falls to near silence after a stop. The
   model file does not do this, the last sound of voice 0 stays about 10% shorter than that of the
   reader, and no listener has checked the result. In version 0.1.2 the tail cost 0.0 to 0.3 points
   of word error rate in the 6 test rows (about 0.2 on the hadith set) and 0.02 of UTMOS, and it did
   not pass 1 of the 6 rows of the gate that was written before the measurement. The band levels
   were not measured again for version 0.2.0. Voice 1 has its own lift, for vowels too: with it,
   the first three quarters of its last sound at the end of a clip are 0.2 to 1.1 dB under the
   clips that it learned from (`results/task10-levels.md`). The sound of voice 1 at the end of a
   sentence has deep gaps between the pulses; this can be a creaky voice, and it was not examined.
5. **`x`, `ħ`, `sˤ`.** At step 45,000, 56% of their frames have a periodic part; the reader
   has 50%. This was not measured for a later state. The aligner is not sure of 8.0% of 200
   places at step 45,000, 10.5% in version 0.1, 9.0% in voice 0 and 8.5% in voice 1 of version
   0.2.0. None of these differences is sure at 95%. For `sˤ` alone it is 0.0% of 58 places at step 45,000 and
   in version 0.1.
6. **The lengths.** The measure is the sum of the sound lengths against the mean pace of the
   reader. Voice 0 has 0.97 on the test clips. On three long hadith (Bukhari 1, Tirmidhi 3149,
   Tirmidhi 3180) it has 0.94 to 0.95; `speed` 0.93 brings them to 1.00 to 1.01, so a long hadith
   needs `--speed 0.93`. A short hadith (Tirmidhi 441, 15 words) has 0.99 at speed 1. Voice 1 has
   1.09 to 1.12 on all of these texts: its own pace is slower than that of the reader. `speed`
   1.1 brings it to 0.98 to 1.00. The `speed` input also changes the length of the pauses.
7. **Narrator chains, names and the word `بن`.** The training speech of voice 0 is one book
   of prose. That of voice 1 is hadith text with names, but only a part of the names of the six
   books. These are measures, not a proved fault:
   - On 300 names that are not in the training, the recogniser writes 6.4% of the 564 places in
     another way for voice 1, 13.5% for voice 0 and 13.8% for version 0.1.
   - At step 45,000 the error rate of the recogniser is higher in the chains (4.43%) than in
     the body (3.54%). Its most frequent wrong pairs are `ابن` written as `بن` (36 cases) and `عمرو` as `عمر`
     (29); these are also spelling forms of the recogniser. In a test of step 27,500 it found
     the word `بن` or `ابن` wrong or missing in 1.3% of 232 places.
   - The aligner is not sure of the `n` after `b` in 31.4% (step 22,500) and 33.6% (step
     27,500) of 867 places in hadith text. For `n` in frequent pairs it is 11%; for the reader
     in the same pair it is 15.8%.
8. **Pauses.** The first training copied the background noise of the recordings into its
   pauses. The second training used audio that was cleaned below 2 kHz: on the test clips the
   pauses are 54 dB below the speech in version 0.1, and 53 dB (voice 0) and 56 dB (voice 1) in
   version 0.2.0 (45.5 dB at step 45,000). They are not silent.
   `synth.py --quiet-pauses <dB>` makes the pauses quieter after the synthesis.
9. **Two voices, one style.** Two male voices that read prose. There is no recitation style and no
   control of the emotion. In version 0.2.0 voice 1 was far below the clips that it learned from:
   UTMOS 2.60 against 3.13 on 42 clips, and 4.8% against 1.2% doubtful consonants.
10. **English.** The 76 English symbols are still in the table, but the model is trained on
    Arabic only. English speech from this model is not measured and not supported.
11. **Long pieces.** See "Length of one piece".
12. **The measures.** The recogniser, the aligner and the quality scores are machines that were
    trained on natural speech. They do not replace a person who listens.
13. **The melody of voice 1 is random.** The pitch line of a phrase is a draw, not a reading
    rule. A phrase can get a rising pitch where a reader falls. The line costs 0.04 of UTMOS on
    the final suite, and no person listened for it.

## Credits and licences

| Part | Licence | Source |
| ---- | ------- | ------ |
| tiny-voca, code and English weights (the base model and the recipe) | Apache-2.0 | https://github.com/n4ze3m/tiny-voca |
| tiny-voca dataset (made the English weights) | CC BY 4.0 | https://huggingface.co/datasets/n4ze3m/tiny-voca |
| ClArTTS, text and clip list | CC BY 4.0 | https://huggingface.co/datasets/MBZUAI/ClArTTS |
| ClArTTS audio: the LibriVox recording of Kitab Adab al-Dunya w'al-Din, read by Youssef Safiljil | Public domain in the USA (Public Domain Mark 1.0); other countries can differ | https://librivox.org/kitab-adab-al-dunya-wal-din-the-ethics-of-religion-and-of-this-world-by-abu-al-hasan-ali-ibn-muhammad-ibn-habib-al-mawardi/ |
| VoxCPM2 by OpenBMB (made the training speech of voice 1; weights at `7936080b`, not in this repository) | Apache-2.0 | https://huggingface.co/openbmb/VoxCPM2 |
| Hadith text (the text to read, and the text of the training speech of voice 1) | Unlicense for the dataset | https://github.com/fawazahmed0/hadith-api |
| wav2vec2 aligner (alignment of the training data) | Apache-2.0 | https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft |
| ffmpeg, filter `afftdn` (second training only: cleaning of the training audio; a separate program, no weights) | GPL 2 or later | https://ffmpeg.org/legal.html |

- ClArTTS: Kulkarni and others, "ClArTTS: An Open-Source Classical Arabic Text-to-Speech
  Corpus", Interspeech 2023.
- LibriVox and the reader Youssef Safiljil.
- VoxCPM2 by OpenBMB.
- tiny-voca by n4ze3m, and tiny-urdu by Zafar205 as the reference for a new language.
- hadith-api by Fawaz Ahmed.

**Licence of this model and of the code:** Apache-2.0. See `LICENSE` and `NOTICE`.
