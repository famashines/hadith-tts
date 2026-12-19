# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "huggingface-hub",
#     "numpy",
#     "onnx",
#     "onnxruntime",
#     "pyarrow",
#     "tiny-voca @ git+https://github.com/n4ze3m/tiny-voca@8ecb8f250ef9a7fea00a885662b80053e9de81ed",
#     "torch==2.6.0",
#     "torchaudio==2.6.0",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu124" }
# torchaudio = { index = "pytorch-cu124" }
#
# [[tool.uv.index]]
# name = "pytorch-cu124"
# url = "https://download.pytorch.org/whl/cu124"
# explicit = true
# ///
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import model as repository
from model import CACHE

ROOT = Path(__file__).resolve().parent
TASK5 = CACHE / "task5"
RELEASED = TASK5 / "runs" / "arm-2-61768b25223c" / "step-00070000.pt"
DATA, FEATURES, CONFIG = TASK5 / "data" / "arm-2", TASK5 / "data" / "features", TASK5 / "start" / "config.json"
HOME = CACHE / "pitch"
STOP = HOME / "stop"
ARMS = {"control": {}, "spread-0.5": {"pitch_spread": 0.5}, "spread-0": {"pitch_spread": 0.0},
        "phrase": {"phrase_fall": 2.0, "phrase_spread": 2.0}}
STEPS = 2500
RECIPE = ("--batch-frames 6000 --max-batch 32 --learning-rate 2e-4 --warmup 200 --lr-half-life 100000 --gan-start 22500 --gan-ramp 5625 "
          "--teacher-hold 7500 --teacher-ramp 15000 --save-every 500 --keep-every 2500 --log-every 50 --validation-size 32 --max-seconds 86400").split()
SEMITONES = 12 / np.log(2)
LINE = {"voice": 1, "mean": 1.61, "sd": 2.67, "salt": 0}
CANDIDATE = ("line-a", "e8e18bb284aaa87674911c24caf93574851adcf405c04e19240dc7ba3d186896")


def phrases(row, true, pred, good, stops):
    ends = np.cumsum(row["durations"])
    starts = ends - np.array(row["durations"])
    cuts = [0] + [int(e) for t, s, e in zip(row["tokens"], starts, ends) if t in stops and e > s] + [len(true)]
    for k, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        idx = np.arange(a, b)[good[a:b]]
        if len(idx) >= 30:
            yield k, len(cuts) - 1, idx, (idx - idx[0]) / (idx[-1] - idx[0])


def line(tokens, durations, owner, voiced, stops, mean, sd, salt):
    import torch

    present = (stops[tokens] & (durations > 0)).long()
    phrase_of_token = present.cumsum(1) - present
    phrase = phrase_of_token.gather(1, owner)
    place = torch.arange(tokens.shape[1], device=tokens.device)[None]
    mixed = torch.zeros_like(tokens).scatter_add(1, phrase_of_token, tokens * (torch.remainder(place, 13) + 1)) + salt
    first = (torch.remainder(mixed * 7919 + 1, 10007).float() + 0.5) / 10007
    second = (torch.remainder(mixed * 104729 + 3, 10009).float() + 0.5) / 10009
    drawn = torch.sqrt(-2 * torch.log(first)) * torch.cos(2 * math.pi * second)
    sung = voiced.float()
    count = torch.zeros_like(tokens, dtype=sung.dtype).scatter_add(1, phrase, sung)
    rank = sung.cumsum(1) - (count.cumsum(1) - count).gather(1, phrase)
    size = count.gather(1, phrase)
    x = ((rank - 1) / (size - 1).clamp_min(1)).clamp(0, 1)
    return (mean + sd * drawn.gather(1, phrase)) / SEMITONES * (x - 0.5) * (size >= 30).float()


def exporter(model, mean, sd, salt, voice, external_noise=False):
    import torch
    from tiny_voca import export as E
    from tiny_voca.text import SYMBOL_TO_ID

    stops = torch.zeros(model.config.vocab_size, dtype=torch.bool)
    stops[[SYMBOL_TO_ID[s] for s in (",", ".")]] = True

    class Lines(E.Exportable):
        def __init__(self):
            super().__init__(model, external_noise, optimized=True)
            self.register_buffer("stops", stops, persistent=False)
            self.active = False
            model.prosody_head.register_forward_hook(lambda module, inputs, output: self.lined(output) if self.active else output)

        def lined(self, output):
            durations = self.ends - torch.cat((torch.zeros_like(self.ends[:, :1]), self.ends[:, :-1]), dim=1)
            voiced = model.vowel_tokens[self.tokens].gather(1, self.owner) | (output[..., 1] > 0)
            added = line(self.tokens, durations, self.owner, voiced, self.stops, mean, sd, salt) * (self.voice == voice).to(output.dtype)[:, None]
            return torch.cat((output[..., :1] + added[..., None], output[..., 1:]), dim=-1)

        def forward(self, tokens, stress, voice_id, *rest):
            owners, me = E._FrameOwners, self

            class Owners:
                @staticmethod
                def apply(ends, frame):
                    me.owner, me.ends = owners.apply(ends, frame), ends
                    return me.owner

            self.tokens, self.voice, self.active, E._FrameOwners = tokens, voice_id, True, Owners
            try:
                return super().forward(tokens, stress, voice_id, *rest)
            finally:
                self.active, E._FrameOwners = False, owners

    return Lines().eval()


def lined(name, mean=LINE["mean"], sd=LINE["sd"], salt=LINE["salt"]):
    import onnxruntime as ort
    import torch
    from tiny_voca import export as E

    model, _ = loaded(RELEASED)
    out = HOME / "lines" / f"{name}.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    axes = {"tokens": {1: "tokens"}, "stress": {1: "tokens"}, "audio": {1: "samples"}, "durations": {1: "tokens"}}
    files = {}
    for kind, module in (("usual", E.Exportable(model, True, optimized=True).eval()), ("zero", exporter(model, 0.0, 0.0, 0, LINE["voice"], True)),
                         ("lines", exporter(model, float(mean), float(sd), int(salt), LINE["voice"], True))):
        files[kind] = out.with_name(f"{name}-{kind}-noise.onnx")
        inputs = (*E.example_inputs(), torch.randn(1, model.config.hop * model.config.max_frames))
        with torch.no_grad():
            torch.onnx.export(module, inputs, str(files[kind]), input_names=[*E.INPUTS, "noise"], output_names=list(E.OUTPUTS),
                              dynamic_axes={**axes, "noise": {1: "noise_samples"}}, opset_version=17, do_constant_folding=True, dynamo=False)
    sessions = {kind: ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]) for kind, path in files.items()}
    rows = [row for row in map(json.loads, (DATA / "validation.jsonl").open()) if row["speaker"] == "b1"][:8]
    noise = np.random.default_rng(0).standard_normal((1, model.config.hop * model.config.max_frames)).astype(np.float32)
    largest = {}
    for row in rows:
        ids = np.array([row["tokens"]], np.int64)
        for voice in (0, 1):
            feed = {"tokens": ids, "stress": np.zeros_like(ids), "voice": np.array([voice]), "speed": np.ones(1, np.float32),
                    "pitch_shift": np.zeros(1, np.float32), "pitch_range": np.ones(1, np.float32), "noise": noise}
            audio = {kind: session.run(None, feed)[0] for kind, session in sessions.items()}
            for kind in ("zero", "lines"):
                largest[kind, voice] = max(largest.get((kind, voice), 0.0), float(np.abs(audio[kind] - audio["usual"]).max()))
    print("largest sample difference to the usual export: " + ", ".join(f"{kind} voice {voice} {value:.2e}" for (kind, voice), value in largest.items()))
    assert largest["zero", 0] == largest["zero", 1] == largest["lines", 0] == 0.0 and largest["lines", 1] > 0.01, largest
    with torch.no_grad():
        torch.onnx.export(exporter(model, float(mean), float(sd), int(salt), LINE["voice"]), E.example_inputs(), str(out), input_names=list(E.INPUTS),
                          output_names=list(E.OUTPUTS), dynamic_axes=axes, opset_version=17, do_constant_folding=True, dynamo=False)
    for path in files.values():
        path.unlink()
    print(f"PASS: {out}: voice 0 and a zero line are equal to the usual export sample for sample; voice 1 has a line "
          f"(mean {mean} st, SD {sd} st, salt {salt})")


def draws(tokens, durations, voiced, stops, salt):
    present = np.isin(tokens, stops) & (durations > 0)
    phrase_of_token = np.cumsum(present) - present
    mixed = np.bincount(phrase_of_token, tokens * (np.arange(len(tokens)) % 13 + 1)).astype(np.int64) + salt
    first = (np.remainder(mixed * 7919 + 1, 10007) + 0.5) / 10007
    second = (np.remainder(mixed * 104729 + 3, 10009) + 0.5) / 10009
    drawn = np.sqrt(-2 * np.log(first)) * np.cos(2 * math.pi * second)
    sung = np.bincount(np.repeat(phrase_of_token, durations), voiced, minlength=len(drawn))
    return drawn[sung >= 30]


def cost(*names):
    from evaluation import corpus, pipeline, qaala
    from hadith_tts import phones

    stops = [phones.SYMBOL_TO_ID[s] for s in (",", ".")]
    runs = {name: {row["id"]: row for row in map(json.loads, (qaala.HOME / "runs" / name / "rows.jsonl").open())} for name in ("level-voice1", *names)}
    rows = corpus.load("development")
    for name, salt in zip(names, range(len(names))):
        model = HOME / "lines" / f"line-{name.split('-')[1]}.onnx"
        found = []
        for row in rows:
            speech = pipeline.synthesize(row, qaala.Settings(voice=1), model)
            ends = np.cumsum([len(part) for part in row["parts"]])
            frames = np.split(speech.voiced.astype(float), np.cumsum([speech.durations[a - len(part):a].sum() for a, part in zip(ends, row["parts"])])[:-1])
            z = np.concatenate([draws(np.array(part), speech.durations[a - len(part):a], sung, stops, salt) for a, part, sung in zip(ends, row["parts"], frames)])
            old, new = runs["level-voice1"][row["id"]], runs[name][row["id"]]
            wer = lambda run, kind: float(run[kind]["errors"]) / float(run[kind]["words"])
            found.append((np.abs(z).max() if len(z) else 0.0, wer(new, "whisper") - wer(old, "whisper"), wer(new, "fast") - wer(old, "fast"),
                          new["quality"]["UTMOS"] - old["quality"]["UTMOS"], *z))
        largest = np.array([row[0] for row in found])
        every = np.concatenate([row[4:] for row in found])
        print(f"{name}: {len(every)} drawn lines in {len(found)} texts; z mean {every.mean():+.2f} SD {every.std():.2f} largest {np.abs(every).max():.2f}; "
              f"line {LINE['mean']:+.2f} + {LINE['sd']:.2f} z st: largest {np.abs(LINE['mean'] + LINE['sd'] * every).max():.1f} st")
        table = np.array([row[:4] for row in found])
        for low, high in ((0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 10)):
            keep = (largest >= low) & (largest < high)
            print(f"  largest |z| {low}-{high}: {keep.sum():3d} texts, change WER Whisper {table[keep, 1].mean() * 100:+.2f}, "
                  f"FastConformer {table[keep, 2].mean() * 100:+.2f} points, UTMOS {table[keep, 3].mean():+.3f}")
        worst = table[np.argsort(-table[:, 1])[:10]]
        print(f"  10 texts with the largest Whisper rise: {worst[:, 1].sum() / len(table) * 100:+.2f} of {table[:, 1].mean() * 100:+.2f} points; their largest |z| {np.round(worst[:, 0], 1).tolist()}")


def phrase_terms(pred, true, sung, tokens, durations, stops):
    import torch

    stop = (torch.isin(tokens, stops) & (durations > 0)).long()
    phrase = torch.cumsum(stop, 1) - stop
    falls, spreads = [], []
    for row in range(len(tokens)):
        ids = torch.repeat_interleave(phrase[row], durations[row])
        for k in ids.unique():
            where = ((ids == k) & (sung[row, :len(ids)] > 0.5)).nonzero().squeeze(1)
            if len(where) < 30:
                continue
            x = (where - where[0]).float() / (where[-1] - where[0])
            x = x - x.mean()
            fits = []
            for y in (pred[row, where], true[row, where]):
                y = y - y.mean()
                slope = (x * y).sum() / x.square().sum()
                fits.append((slope, (y - slope * x).square().mean().add(1e-8).sqrt()))
            falls.append((fits[0][0] - fits[1][0]).abs())
            spreads.append((fits[0][1] - fits[1][1]).abs())
    if not falls:
        return pred.sum() * 0, pred.sum() * 0
    return torch.stack(falls).mean(), torch.stack(spreads).mean()


def run(*arguments):
    import torch

    repository.install()
    from tiny_voca import train as T
    from tiny_voca.text import SYMBOL_TO_ID

    stops = torch.tensor(sorted(SYMBOL_TO_ID[s] for s in (",", ".")))
    T.WEIGHTS.update(phrase_fall=0.0, phrase_spread=0.0)
    plain = T.TrainingSystem.objective

    def objective(self, batch, probability, weights=T.WEIGHTS, random_phase=True):
        m, seen = self.model, []
        m.predict_prosody = lambda frames, mask: seen.append(type(m).predict_prosody(m, frames, mask)) or seen[-1]
        try:
            loss, terms, auxiliary = plain(self, batch, probability, weights, random_phase)
        finally:
            del m.predict_prosody
        mask = torch.arange(batch["prosody"].shape[1], device=loss.device) < batch["frame_lengths"][:, None]
        sung = mask * batch["prosody"][..., 1] * batch["pitch_trusted"]
        fall, spread = phrase_terms(seen[0][1].float()[..., 0], batch["prosody"][..., 0], sung, batch["tokens"], batch["durations"], stops.to(loss.device))
        loss = loss + weights.get("phrase_fall", 0) * fall + weights.get("phrase_spread", 0) * spread
        terms.update(phrase_fall=fall.detach(), phrase_spread=spread.detach())
        return loss, terms, auxiliary

    T.TrainingSystem.objective = objective
    sys.argv = ["tiny_voca.train", *arguments]
    T.main()


def selftest():
    import torch

    x = torch.linspace(0, 1, 40)
    true = torch.cat((-0.1 * x, -0.1 * x))[None]
    pred = torch.cat((-0.3 * x, -0.3 * x + 0.05 * torch.sin(20 * x)))[None]
    tokens, durations = torch.tensor([[5, 9, 5, 9]]), torch.tensor([[39, 1, 39, 1]])
    fall, spread = phrase_terms(pred, true, torch.ones(1, 80), tokens, durations, torch.tensor([9]))
    assert abs(fall.item() - 0.2) < 0.02, fall
    assert 0.005 < spread.item() < 0.04, spread
    same = phrase_terms(true, true, torch.ones(1, 80), tokens, durations, torch.tensor([9]))
    assert max(v.item() for v in same) < 1e-3, same
    tokens = torch.tensor([[1, 40, 41, 42, 6, 50, 51, 7, 60, 61, 6, 2]])
    durations = torch.tensor([[2, 20, 15, 10, 5, 30, 20, 4, 25, 20, 3, 1]])
    owner = torch.repeat_interleave(torch.arange(tokens.shape[1]), durations[0])[None]
    voiced = torch.ones_like(owner, dtype=torch.bool)
    added = line(tokens, durations, owner, voiced, torch.isin(torch.arange(90), torch.tensor([6, 7])), 0.0, 1.0, 5)
    ends = durations[0].cumsum(0) - 1
    last = [ends[4], ends[7], ends[10]]
    expected = draws(tokens[0].numpy(), durations[0].numpy(), voiced[0].numpy().astype(float), [6, 7], 5)
    assert np.allclose([added[0, k].item() * SEMITONES / 0.5 for k in last], expected, atol=1e-4), (added, expected)
    print(f"PASS: phrase fall {fall.item():.3f} (0.2 expected), phrase spread {spread.item():.3f}, 0 for the same curve; "
          f"the numpy draws equal the draws of the model file ({len(expected)} phrases)")


def loaded(state_path):
    import torch

    repository.install()
    from tiny_voca import Config, TinyVoca
    from tiny_voca.text import SYMBOL_TO_ID

    state = torch.load(state_path, map_location="cpu", weights_only=True)
    model = TinyVoca(Config.from_dict(state["config"])).eval()
    model.load_state_dict({k.removeprefix("model."): v for k, v in state["system"].items() if k.startswith("model.")})
    return model, {SYMBOL_TO_ID[s] for s in (",", ".")}


def pitches(model, row, root=FEATURES):
    import torch
    from tiny_voca.data import continuous_pitch
    from tiny_voca.text import SYMBOL_TO_ID

    stored = torch.load(root / row["path"], map_location="cpu", weights_only=True)
    pitch, trusted = continuous_pitch(stored["prosody"][:, 0], stored["prosody"][:, 1])
    tokens, speakers = torch.tensor([row["tokens"]]), torch.tensor([model.config.speakers.index(row["speaker"])])
    with torch.no_grad():
        hidden, mask = model.encode(tokens, torch.tensor([row["stress"]]), torch.tensor([tokens.shape[1]]), speakers)
        frames, frame_mask, _ = model.expand(hidden, torch.tensor([row["durations"]]), mask, speakers)
        prosody = model.predict_prosody(frames, frame_mask)[1]
        durations = torch.tensor([row["durations"]])
        owner = torch.searchsorted(durations.cumsum(1), torch.arange(prosody.shape[1])[None], right=True).clamp(max=tokens.shape[1] - 1)
        voiced = model.vowel_tokens[tokens].gather(1, owner) | (prosody[..., 1] > 0)
        stops = torch.zeros(model.config.vocab_size, dtype=torch.bool)
        stops[[SYMBOL_TO_ID[s] for s in (",", ".")]] = True
        added = line(tokens, durations, owner, voiced, stops, LINE["mean"], LINE["sd"], LINE["salt"]) * float(speakers.item() == LINE["voice"])
    pred = prosody[0, :, 0].numpy()
    return pitch.numpy(), pred, (trusted * stored["prosody"][:, 1]).numpy() > 0.5, pred + added[0].numpy()


def check(state_path, manifest=DATA / "validation.jsonl", speaker="b1", limit=200):
    model, stops = loaded(state_path)
    rows = [row for row in map(json.loads, Path(manifest).open()) if row["speaker"] == speaker and "-copy" not in row["id"]][:int(limit)]
    clips = []
    for row in rows:
        true, pred, good, other = pitches(model, row)
        clips.append((true, pred, good, other, list(phrases(row, true, pred, good, stops))))
    found = {key: [] for key in ("fall", "spread", "rest", "end", "same", "clip", "error")}
    for true, pred, good, other, cut in clips:
        middle, curves = np.median(true[good]), ([], [], [])
        for _, _, idx, x in cut:
            values = []
            for k, y in enumerate((true[idx], pred[idx], other[idx])):
                tail, line = idx >= idx[-1] - 14, np.polyfit(x, y * SEMITONES, 1)
                values.append((line[0], np.std(y * SEMITONES), np.std(y * SEMITONES - np.polyval(line, x)), (y[tail].mean() - middle) * SEMITONES))
                curves[k].append(np.interp(np.linspace(0, 1, 20), x, y))
            for key, measured in zip(("fall", "spread", "rest", "end"), zip(*values)):
                found[key].append(measured)
            found["error"].append(tuple(abs(value[0] - values[0][0]) for value in values))
        found["clip"].append(tuple(np.std(y[good]) * SEMITONES for y in (true, pred, other)))
        same = [[np.corrcoef(c[i] - c[i].mean(), c[j] - c[j].mean())[0, 1] for i in range(len(c)) for j in range(i + 1, len(c))] for c in curves]
        found["same"] += list(zip(*same))
    result = {key: np.array(values).mean(0) for key, values in found.items()}
    falls = np.array(found["fall"])
    print(f"{Path(state_path).name}, {speaker}, {len(rows)} clips, {len(falls)} phrases; columns: recorded, predicted, "
          "predicted with the line of pitch.LINE")
    for key, values in result.items():
        print(f"  {key:8s}" + "".join(f" {value:+6.2f}" for value in values))
    print("  fall SD " + "".join(f" {value:+6.2f}" for value in falls.std(0)))
    print("  fall RMS" + "".join(f" {value:+6.2f}" for value in np.sqrt(np.square(falls).mean(0))))
    print(f"  fall r with the recording: predicted {np.corrcoef(falls[:, 0], falls[:, 1])[0, 1]:+.2f}")
    return result


def seeds(state_path=RELEASED):
    model, stops = loaded(state_path)
    folders = [CACHE / "task4" / f"pilot-voxcpm2-vb1s{seed}" / "aligned" for seed in (2, 3)]
    clips = [{row["text"]: row for row in map(json.loads, (folder / "pass2" / "train.jsonl").open())} for folder in folders]
    seen = {row["text_hash"] for row in map(json.loads, (DATA / "train.jsonl").open())}
    print(f"pilot texts in the training data: {sum(row['text_hash'] in seen for row in clips[0].values())} of {len(clips[0])}")
    slopes = []
    for text in sorted(set(clips[0]) & set(clips[1])):
        found = []
        for folder, clip in zip(folders, clips):
            true, pred, good, _ = pitches(model, clip[text], folder / "features")
            found.append({k: [np.polyfit(x, y[idx] * SEMITONES, 1)[0] for y in (true, pred)] for k, _, idx, x in phrases(clip[text], true, pred, good, stops)})
        slopes += [(found[0][k][0], found[1][k][0], found[0][k][1], clips[0][text]["id"].split("-")[-1][0] == "p") for k in set(found[0]) & set(found[1])]
    for name, keep in (("all", lambda part: True), ("parts of hadith", bool)):
        report(name, [row[:3] for row in slopes if keep(row[3])])


def report(name, slopes):
    slopes = np.array(slopes)
    measures = {
        "fall seed 2": lambda s2, s3, st: s2.mean(), "fall seed 3": lambda s2, s3, st: s3.mean(), "fall student": lambda s2, s3, st: st.mean(),
        "error seed 3 against seed 2": lambda s2, s3, st: np.abs(s3 - s2).mean(), "error student against seed 2": lambda s2, s3, st: np.abs(st - s2).mean(),
        "error mean of all against seed 2": lambda s2, s3, st: np.abs(s2.mean() - s2).mean(),
        "r seed 3 with seed 2": lambda s2, s3, st: np.corrcoef(s2, s3)[0, 1], "r student with seed 2": lambda s2, s3, st: np.corrcoef(s2, st)[0, 1]}
    draws = np.random.default_rng(0).integers(0, len(slopes), (2000, len(slopes)))
    print(f"{name}: {len(slopes)} phrases spoken with teacher seeds 2 and 3 (same voice, same text), st, 95% interval")
    for key, measure in measures.items():
        low, high = np.percentile([measure(*slopes[draw].T) for draw in draws], (2.5, 97.5))
        print(f"  {key:34s} {measure(*slopes.T):+6.2f} [{low:+.2f}, {high:+.2f}]")


def context(limit=100000):
    import torch

    repository.install()
    from tiny_voca.data import continuous_pitch
    from tiny_voca.text import SYMBOL_TO_ID

    stops, comma = {SYMBOL_TO_ID[s] for s in (",", ".")}, SYMBOL_TO_ID[","]
    rows = [row for row in map(json.loads, (DATA / "train.jsonl").open()) if row["speaker"] == "b1" and "-copy" not in row["id"]][:int(limit)]
    table, clip = [], []
    for number, row in enumerate(rows):
        stored = torch.load(FEATURES / row["path"], map_location="cpu", weights_only=True)
        pitch, trusted = continuous_pitch(stored["prosody"][:, 0], stored["prosody"][:, 1])
        true, good = pitch.numpy(), (trusted * stored["prosody"][:, 1]).numpy() > 0.5
        stop_after = [t for t, d in zip(row["tokens"], row["durations"]) if t in stops and d > 0]
        part = int(row["provenance"]["source_id"].split("-")[-1])
        for k, n, idx, x in phrases(row, true, true, good, stops):
            kind = stop_after[k] if k < len(stop_after) else 0
            table.append([1, k, n, k == 0, k == n - 1, k / max(n - 1, 1), kind == comma, idx[0] / 94, (idx[-1] - idx[0]) / 94,
                          len(row["tokens"]) / 100, part, part == 1, np.polyfit(x, true[idx] * SEMITONES, 1)[0]])
            clip.append(number)
    table, clip = np.array(table, float), np.array(clip)
    features, slope = table[:, :-1], table[:, -1]
    fold = clip % 5
    guess = np.empty_like(slope)
    for f in range(5):
        weights = np.linalg.lstsq(features[fold != f], slope[fold != f], rcond=None)[0]
        guess[fold == f] = features[fold == f] @ weights
    r2 = 1 - np.square(slope - guess).sum() / np.square(slope - slope.mean()).sum()
    print(f"{len(slope)} phrases of {len(rows)} voice 1 training clips: slope mean {slope.mean():+.2f}, SD {slope.std():.2f} st")
    print(f"context features (place and count of the phrase, stop, start time, length, part number): cross-validated R2 {r2:.3f}")
    print(f"  mean error {np.abs(slope - guess).mean():.2f} st, one slope for all {np.abs(slope - slope.mean()).mean():.2f} st")


def lines(state_path=RELEASED, limit=100000):
    model, stops = loaded(state_path)
    rows = [row for row in map(json.loads, (DATA / "train.jsonl").open()) if row["speaker"] == "b1" and "-copy" not in row["id"]][:int(limit)]
    found = []
    for row in rows:
        true, pred, good, _ = pitches(model, row)
        found += [(len(idx), *(np.polyfit(x, y[idx] * SEMITONES, 1)[0] for y in (true, pred))) for _, _, idx, x in phrases(row, true, pred, good, stops)]
    found = np.array(found)
    print(f"{len(found)} phrases of {len(rows)} voice 1 training clips, slope in st; line to add: mean and SD")
    for low, high in ((30, 60), (60, 100), (100, 200), (200, 10000), (30, 10000)):
        length, recorded, predicted = found[(found[:, 0] >= low) & (found[:, 0] < high)].T
        extra = np.sqrt(max(recorded.var() - predicted.var(), 0))
        print(f"  {low:4d}-{high:<5d} frames {len(length):5d}: recorded {recorded.mean():+.2f} SD {recorded.std():.2f}, predicted {predicted.mean():+.2f} "
              f"SD {predicted.std():.2f}, r {np.corrcoef(recorded, predicted)[0, 1]:+.2f}; line {recorded.mean() - predicted.mean():+.2f} SD {extra:.2f}")


def train(arm, steps=STEPS):
    run = HOME / arm
    if (run / f"step-{70000 + int(steps):08d}.pt").exists():
        return print(f"{arm}: step {70000 + int(steps):,} is there")
    if busy := subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip():
        sys.exit(f"FAIL: the GPU has another job: {busy}")
    begin = ["--resume", run / "last.pt"] if (run / "last.pt").exists() else ["--init-from", RELEASED]
    subprocess.run(["uv", "run", str(ROOT / "pitch.py"), "run", "--train", DATA / "train.jsonl", "--validation", DATA / "validation.jsonl",
                    "--output", run, "--config", CONFIG, "--steps", str(70000 + int(steps)), "--stop-file", STOP, *RECIPE,
                    "--weights", json.dumps(ARMS[arm]), *begin], cwd=ROOT, check=True, env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})


def export(arm, step=70000 + STEPS):
    state = HOME / arm / f"step-{int(step):08d}.pt"
    onnx = HOME / arm / "onnx" / f"{state.stem}.onnx"
    if not onnx.exists():
        subprocess.run(["uv", "run", str(ROOT / "model.py"), "check", str(state), str(onnx)], cwd=ROOT, check=True)
    print(onnx)
    return onnx


def release(version):
    name, digest = CANDIDATE
    model, _ = loaded(RELEASED)
    from tiny_voca import export as E

    out = CACHE / f"release-{version}"
    out.mkdir(exist_ok=True)
    onnx, facts = out / f"hadith-tts-{version}.onnx", out / f"hadith-tts-{version}.json"
    shutil.copyfile(HOME / "lines" / f"{name}.onnx", onnx)
    form = {"mute": list(model.config.mute)} if model.config.mute else {}
    facts.write_text(json.dumps({**E.metadata(model, RELEASED), **form, "line": LINE}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sums = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (onnx, facts)}
    assert sums[onnx.name] == digest, sums
    (out / "SHA256SUMS").write_text("".join(f"{value}  {key}\n" for key, value in sums.items()))
    print(out, sums)


if __name__ == "__main__":
    commands = {"check": check, "seeds": seeds, "context": context, "lines": lines, "lined": lined, "cost": cost, "train": train, "export": export, "run": run, "selftest": selftest, "release": release}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit("usage: uv run pitch.py check <state> [manifest speaker limit] | seeds [state] | context | lines [state] | lined <name> [mean sd salt] | cost <run>... | train <arm> [steps] | export <arm> [step] | release <version> | selftest")
    commands[sys.argv[1]](*sys.argv[2:])
