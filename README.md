# hadith-tts

A small text-to-speech model for Classical Arabic hadith text. It makes a wave file and the
time of each word, so that an app can highlight each word while its audio plays.

- Version 0.3.1. It uses the model file of version 0.3.0.
- About 4.5 million parameters, one ONNX file of 21.4 MB.
- It runs on a CPU with ONNX Runtime. It needs no GPU.
- Two voices, 24 kHz: voice 0 (the default) learned from the recordings of a real reader, and
  voice 1 is a designed machine voice with more pitch movement.
- The input is Arabic text with full vowel marks.
- Apache-2.0.

In a search on 12 December 2026 we found no other open speech model made for hadith, and no
hadith audio with word times.

Website: https://hadith-tts.famashines.com

## Listen

The [player page](https://hadith-tts.famashines.com/player.html) plays audio of the model and
highlights each word while it sounds.

## Setup

You need `git`, Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

1. Get the code.

   ```
   git clone https://github.com/famashines/hadith-tts.git
   cd hadith-tts
   ```

2. Get the model file. It is an asset of the release
   [v0.3.0](https://github.com/famashines/hadith-tts/releases/tag/v0.3.0).

   ```
   curl -L -O https://github.com/famashines/hadith-tts/releases/download/v0.3.0/hadith-tts-0.3.0.onnx
   ```

3. Check the SHA-256 of the file. The command must print `hadith-tts-0.3.0.onnx: OK`.

   ```
   echo "e8e18bb284aaa87674911c24caf93574851adcf405c04e19240dc7ba3d186896  hadith-tts-0.3.0.onnx" | sha256sum -c
   ```

   On macOS use `shasum -a 256 -c` in place of `sha256sum -c`. The release also has the file
   `SHA256SUMS`.

4. Make the first audio from one text with vowel marks. `uv` installs numpy, onnx, onnxruntime
   and soundfile for this command.

   ```
   uv run synth.py --onnx hadith-tts-0.3.0.onnx "إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ، وَإِنَّمَا لِكُلِّ امْرِئٍ مَا نَوَى" --out out
   ```

   The command writes `out/text.wav` (24 kHz, 16 bit, one channel) and `out/text.json`, and it
   prints the length of the audio. Add `--voice 1` for the second voice.

With no `uv`: install the Python packages numpy, onnxruntime and soundfile (and onnx for
`--stretch-ends`), then use
`python3 synth.py` with the same arguments.

The example text is the start of the words of the Prophet in Sahih al-Bukhari, hadith 1. Its
vowel marks are those of [hadith-api](https://github.com/fawazahmed0/hadith-api) (Unlicense).

## Use

### Commands

- **One text.** Put the text in quotation marks, as in "Setup". The files are `text.wav` and
  `text.json`.
- **One hadith by book and number.** The hadith text is not in this repository. This command
  gets the Arabic text of the six books from hadith-api into `data/hadith`:

  ```
  python3 -m hadith_tts.hadith
  ```

  Then give a book (`bukhari`, `muslim`, `abudawud`, `tirmidhi`, `nasai` or `ibnmajah`) and a
  number in place of the text:

  ```
  uv run synth.py --onnx hadith-tts-0.3.0.onnx bukhari 1 --voice 1 --out out
  ```

  The files are `out/bukhari-1.wav` and `out/bukhari-1.json`.
- **Voice.** `--voice 0` is the default, and `--voice 1` is the second voice. In the machine
  measures voice 1 is the better one, but for the word times (see "Benchmarks"), and it is slower.
- **Options.** `--out <folder>` sets the folder of the two files. `--threads <n>` sets the CPU
  threads (default 1). `--quiet-pauses <dB>` makes the pauses of the model quieter.
  `--lift-ends <dB>` sets how much louder `synth.py` makes the last consonant before a pause
  (default 8; 0: off). Voice 1 has its own values for the last sound, vowels too, and this
  option scales them. `--tail <dB>` adds a short room decay after
  the speech: the gain of the decay response in dB (default 44; a larger value is quieter; 0:
  off). `--tail-dry <ms>` adds this decay only in the pauses, with a smooth change of that many ms
  at the edges of the speech (default 10 for voice 1; 0, also under the speech, for voice 0).
  `--stretch-ends <factor>` makes the last sound before each stop longer (default 1:
  off; it makes the recognition test worse). `--band <Hz> <dB> <Q>` makes a band weaker after
  the room decay (default: off; it has zero phase, so the word times stay the same).
  `--band-spare <ms>` keeps the cut off during s, ʃ, sˤ, z, θ, ð, ðˤ, f, x, ħ, h, ɣ, ʕ and q, with
  a smooth change of that many ms. Both are under test for the resonance of voice 1 near 3.75 kHz.
- **Level.** `synth.py` gives both voices the same loudness, about -24 LUFS (ATSC A/85), with
  a gain of +2.6 dB for voice 0 and -9.9 dB for voice 1. A file with a peak over full scale is
  made quieter. The model file does not do this: its raw output of voice 1 can go over full scale.
- `synth.py` needs only the file `hadith-tts-0.3.0.onnx`. The file `hadith-tts-0.3.0.json` of the
  release describes the model for other programs; `synth.py` does not read it.

### Speed

`--speed <value>` changes the speed of the voice. The default is 1, and a smaller value is
slower.

| Voice | Short hadith | Long hadith |
| ----- | ------------ | ----------- |
| 0 | speed 1 | `--speed 0.93`. At speed 1 a long hadith is 5 to 7% short against the reader of the training recordings |
| 1 | speed 1 | speed 1. It is about 10% slower than that reader. `--speed 1.1` gives the pace of the reader |

The word times stay exact at each speed, because they come from the lengths that the model
gives back.

### The fields of a word

`out/text.json` has the field `text` (the input text), the field `words` (one item for each
word, in the sequence of the text), `samples` and `ms` (the length of the audio), and `parts`
(the pieces that the model read one after the other).

| Field of an item of `words` | Meaning |
| --------------------------- | ------- |
| `word` | The word as it is in the text |
| `start_ms`, `end_ms` | The start and the end of the word in the wave file, in milliseconds |
| `start_sample`, `end_sample` | The same times in samples (24,000 samples for one second) |
| `start`, `end` | The position of the word in `text`, in characters: `text[start:end]` is the word. These are not times |
| `number` | The number of the word in the text, from 0 |
| `count` | How many words of the text the item has. It is 1, but for some rare cases (for example a mark that stands alone after a space) |

This command prints the times and the words:

```
python3 -c "import json; [print(w['start_ms'], w['end_ms'], w['word']) for w in json.load(open('out/text.json'))['words']]"
```

### Highlight a word

1. Show the field `text` as it is. Do not normalise it and do not remove characters, or the
   positions `start` and `end` become wrong.
2. Play the wave file.
3. At the play time `t` in milliseconds, find the last item of `words` whose `start_ms` is not
   more than `t`. Highlight the characters from `start` to `end`.
4. Keep the highlight on an item until the next item starts. Thus the highlight does not go
   off in a pause.

An item with no sound has `start_ms` equal to `end_ms`. For the text of the six books the
positions are the same in Python and in JavaScript.

## Benchmarks

The released state is step 70,000 of the third training, with a pitch line for each phrase of
voice 1 (see "How it works"). The model file has about 4.5 million parameters and 21,384,177
bytes (21.4 MB). Voice 0 is the voice of version 0.2.0: with the same noise its audio is equal
sample for sample.

| Measure | Version 0.1 | 0.3.0, voice 0 | 0.3.0, voice 1 | Recordings of the reader |
| ------- | ----------- | -------------- | -------------- | ------------------------ |
| Word error rate (WER), test texts | 4.90% | 4.49% | 2.89% | 9.50% |
| Character error rate (CER), test texts | 1.68% | 1.08% | 0.65% | 3.32% |
| WER, 204 hadith | 4.10% | 3.76% | 2.46% | - |
| UTMOS | 2.50 | 2.50 | 2.67 | 3.20 |
| Doubtful vowels | 1.65% | 1.42% | 0.23% | 3.32% |
| Word times within 40 ms | 98.0% | 99.5% | 99.1% | - |

Of the three model columns, voice 1 has the best value in each row but the word times, where
voice 0 has it. In a paired comparison voice 0 makes fewer word errors than version 0.1 on the hadith
set. Its error rates on the test texts and its naturalness show no clear change.

Against version 0.2.0, voice 1 has the same error rates on the test texts, and UTMOS is 0.04
lower (2.67 against 2.71). On 1,000 new hadith the fall of the pitch in a phrase is -2.37
semitones against -4.17 (the speech that voice 1 learned from: -2.74).

Version 0.3.1 has the same model file, so the table stays the same: its values are for audio with no
processing. `synth.py` now adds the room decay of voice 1 only in the pauses. On 1,000 other new
hadith the sounds of voice 1 decay faster in the speech (451 dB/s against 398), and the word error
rates show no clear change. [MODEL_CARD.md](MODEL_CARD.md) has the values that got a little worse.

How each value is measured:

- **Speed.** One CPU thread of a laptop processor makes 31 to 58 seconds of audio in one second,
  with other programs in use. The file of version 0.2.0 gives 39 to 64 in the same runs. The
  value follows the load of the computer more than the file. The speed is not measured on a
  phone.
- **WER and CER.** A speech recognition model (Whisper large-v3) hears the audio of 205 test
  texts that are not in the training, and its text is compared with the input text. The hadith
  set is 34 hadith from each of the six books, with their narrator chains. The same
  model makes more errors on the real recordings, so a lower value than the reader does not
  mean a better voice. The value shows that the voice says the right words. It does not show
  that the vowels are right.
- **UTMOS.** A machine score of how natural speech sounds, from 1 to 5. It was trained on
  other languages.
- **Doubtful vowels.** The share of the vowels where a second recognition model finds that
  another vowel fits better. A low share does not show that each vowel is right.
- **Word times.** The share of the words whose start and end are both within 40 ms of a
  forced alignment of the same audio.

The values are for the audio of the model with no processing at the stops
(`--lift-ends 0 --tail 0`).

Two runs of the same file do not give the same error rate, so a difference of some tenths of a
point is not a proof. No person listened for these values. The results of version 0.3.0, with
the paired comparison against version 0.2.0, are in
[results/release-0.3.0.md](results/release-0.3.0.md). The results of voice 0, with the paired
comparison against version 0.1, are in [results/release-0.2.0.md](results/release-0.2.0.md).

## How it works

1. **Text to sounds.** The front end (`hadith_tts/`) changes Arabic text with full vowel marks
   to the 90 sound symbols of the model. It applies reading rules: the pause form of a word
   before a pause, the joining of words, the sound of the article, the forms of the
   salutation. It repairs 429 known faults of the source text.
2. **Parts.** A long text is cut at its pause marks into parts of 150 sounds or less. In a
   passage of more than 10 words with no mark, the front end adds a short pause.
3. **Sounds to audio.** The model has the design of
   [tiny-voca](https://github.com/n4ze3m/tiny-voca): a text encoder, a predictor for the
   length, the pitch and the voicing of each sound, and a decoder that makes the audio from a
   pulse source and a noise source. Voice 0 learned from ClArTTS: 10.4 hours of one reader of
   Classical Arabic. Voice 1 learned from 4.1 hours of hadith text that a larger speech model,
   [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), said.
4. **The melody of voice 1.** The model gives one pitch for each sound. For voice 1 the file adds
   a straight line of pitch to each phrase, from one pause mark to the next. Its slope is drawn
   from the slopes of the speech that voice 1 learned from. The draw comes from the sounds of the
   phrase: the same text always gets the same melody, and the phrases of a text get different
   melodies. The file `hadith-tts-0.3.0.json` has the values in the field `line`.
5. **Word times.** The model gives the length of each sound in frames of 256 samples (10.67
   ms). The sum of the lengths gives the start and the end of each word. No second model is
   necessary.
6. **One file.** The parts are joined, with 220 ms of silence after a full stop.

[MODEL_CARD.md](MODEL_CARD.md) has the inputs and the outputs of the ONNX file, the training
and the measured limits of the model.

Voice 1 is a machine voice. It was designed from a text description of a voice, and no recording
of a person was given to the larger model. It can sound like a real person by chance.

## Limits

- **The two voices are below real recordings.** UTMOS gives 2.50 for voice 0, 2.67 for voice 1
  and 3.20 for the recordings of the reader. In version 0.2.0 voice 1 was also far below the
  larger model that it learned from (2.60 against 3.13 on the same texts).
- **The melody of voice 1 is random.** A phrase can get a rising pitch where a reader falls. The
  pitch line costs 0.04 of UTMOS. No person listened for this.
- **The speed of the voice.** At speed 1 voice 0 says a long hadith 5 to 7% short, and voice 1
  is 9 to 12% slower than the reader of the training recordings (see "Speed").
- **Narrator names.** In a test of version 0.2.0 with 300 names that are not in the training,
  the recognition model writes 6.4% of the names in another way for voice 1, and 13.5% for
  voice 0 (version 0.1: 13.8%). Thus the names are better with `--voice 1` only.
- **Vowels.** The vowels have machine checks only.
- **Word times.** They agree with a forced alignment. No person checked them by ear.
- **No listener test.** No person judged the voice for the values in "Benchmarks".
- **No measurement on a phone.** The speed is from a laptop processor.
- **The text must have full vowel marks.** The program adds no vowel marks. It reads a text
  with no marks with wrong sounds, and it gives no error message. A wrong mark in the text is
  a wrong sound in the audio.
- **Pauses.** Some decisions of the front end are open: if a reader stops at each mark of the
  printed text (for example at a comma in a chain of narrators), and where a pause is right
  in a long passage with no mark. The rule for the added pauses comes from one reader of
  prose.
- **The end of a sentence.** The model makes the last consonant before a pause weaker than
  the reader does. `synth.py` makes it louder (`--lift-ends`) and adds a short room decay
  (`--tail`). The model file does not do this. In voice 0 the last sound stays about 10%
  shorter than that of the reader. In version 0.1.2 the tail cost 0.0 to 0.3 points of word error
  rate in the 6 test rows and 0.02 of UTMOS, and it did not pass 1 of the 6 rows of the gate
  that was written before the measurement. In voice 1 the sound at the end of a sentence can be
  creaky; this was not examined.
- **Two male voices, Arabic only.** There is no recitation style and no control of the emotion.

## Disclaimer

No qualified reader of Classical Arabic has checked this model or its audio. The vowels have
machine checks only, so errors in vowels and in pronunciation are possible. Please check the
audio with a qualified reader or a reliable recording before you use it.

## Roadmap

- Audio with word times for all hadith of the six books.
- A voice that is nearer to a recording. In version 0.2.0 voice 1 closed only 20% of the UTMOS
  distance to the larger model that it learned from, so a small model of this design can be at
  its limit.
- Narrator names that are also better in voice 0.
- Phrase endings with the full length of a reader, made by the model. A longer sound made by
  `synth.py` made the recognition test worse.
- A speed measurement on a phone.

## Licence and credits

The code and the model file have the Apache-2.0 licence. See [LICENSE](LICENSE) and
[NOTICE](NOTICE).

They are free for personal and commercial use. You need no permission, and no credit is
necessary. Keep `LICENSE` and `NOTICE` when you pass the code or the model file on.

Credits:

- ClArTTS: Kulkarni and others, "ClArTTS: An Open-Source Classical Arabic Text-to-Speech
  Corpus", Interspeech 2023. The training speech and its text.
- LibriVox and the reader Youssef Safiljil: the recording that ClArTTS is cut from.
- VoxCPM2 by OpenBMB (Apache-2.0): the larger speech model that made the training speech of
  voice 1.
- tiny-voca by n4ze3m: the base model and the training recipe. tiny-urdu by Zafar205: the
  reference for a new language.
- hadith-api by Fawaz Ahmed: the Arabic text of the six books.

[MODEL_CARD.md](MODEL_CARD.md), section "Credits and licences", has the licence of each input.

## Contributing

- [CONTRIBUTING.md](CONTRIBUTING.md): how to report a problem and how to change the code.
- [SECURITY.md](SECURITY.md): how to report a security problem.
- [CHANGELOG.md](CHANGELOG.md): the changes of each version.
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- Issues: https://github.com/famashines/hadith-tts/issues
