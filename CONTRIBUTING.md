# Contributing

Thank you for your help with hadith-tts. An issue is the best start: a wrong sound, a wrong
pause, a wrong word time or a problem with a command.

## Report a problem

- Open an issue at https://github.com/famashines/hadith-tts/issues.
- For a wrong sound or a wrong pause, give the text with its vowel marks, the command that you
  used and what you expected to hear.
- For a security problem, do not open an issue. See [SECURITY.md](SECURITY.md).

## Change the code

1. Make a branch from `main`. Do not commit to `main`.
2. Make one change for each pull request, and keep it small.
3. Run the tests. They need Python 3.10 or newer and numpy:

   ```
   python3 -B -m unittest
   ```

4. If you change a rule of the front end (`hadith_tts/`), add a test with a real example to
   `tests/test_frontend.py`, and run the check over all hadith of the six books. It gets the
   text first, needs no other package and takes some minutes:

   ```
   python3 -m hadith_tts.hadith
   python3 -m hadith_tts.frontend
   ```
5. Give the commit a short title that starts with its kind: `fix:`, `feat:`, `docs:`, `test:`
   or `ci:`.
6. Open a pull request and say what changed and how you tested it.

## Text and data

- Do not add hadith text, recordings or other data to the repository. `python3 -m
  hadith_tts.hadith` gets the hadith text from its source.
- Do not add text or audio with reserved rights.

## Licence of contributions

The project has the Apache-2.0 licence (see [LICENSE](LICENSE)). You agree that your
contribution has the same licence, as section 5 of the licence says.

## Conduct

See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
