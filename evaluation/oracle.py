import json
import sys

import numpy as np

from evaluation import pipeline, signal
from evaluation.qaala import CACHE

SOURCE = CACHE / "src" / "tiny-voca" / "src"
SOURCE_COMMIT = "8ecb8f250ef9a7fea00a885662b80053e9de81ed"
CHECKPOINT = CACHE / "task5" / "runs" / "arm-2-61768b25223c" / "step-00070000.pt"
DATA = CACHE / "task5" / "data" / "arm-2"
CONDITIONS = ("teacher", "teacher timing, pitch and energy", "teacher timing and pitch", "teacher timing", "all from the student", "all from the student, pitch wobble 0.3 st")


def network():
    import subprocess

    import torch

    import model as M

    commit = subprocess.run(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if commit != SOURCE_COMMIT:
        raise SystemExit(f"FAIL: tiny-voca is at {commit}, the pin is {SOURCE_COMMIT}")
    sys.path.insert(0, str(SOURCE))
    M.install()
    from tiny_voca import Config, TinyVoca

    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    weights = state.get("model") or {name.removeprefix("model."): value for name, value in state["system"].items() if name.startswith("model.")}
    found = TinyVoca(Config.from_dict(state["config"])).eval()
    found.load_state_dict(weights, strict=True)
    return found


def clips(split="validation", speaker="b1", limit=None):
    import torch

    rows = [json.loads(line) for line in (DATA / f"{split}.jsonl").open(encoding="utf-8")]
    root = json.loads((DATA / "annotations.json").read_text())["acoustic_root"]
    for row in [row for row in rows if row["speaker"] == speaker][:limit]:
        yield row, torch.load(f"{root}/{row['path']}", map_location="cpu", weights_only=True)


def speak(net, row, stored, condition):
    import torch
    from tiny_voca.data import continuous_pitch

    c = net.config
    if condition == "teacher":
        return stored["wave"].numpy(), row["durations"]
    with torch.inference_mode():
        tokens, stress = torch.tensor([row["tokens"]]), torch.tensor([row["stress"]])
        speaker = torch.tensor([c.speakers.index(row["speaker"])])
        hidden, mask = net.encode(tokens, stress, torch.tensor([tokens.shape[1]]), speaker)
        durations = torch.tensor([row["durations"]]) if condition.startswith("teacher timing") else net.predict_durations(hidden, mask, tokens)
        frames, frame_mask, lengths = net.expand(hidden, durations, mask, speaker)
        inner, prosody = net.predict_prosody(frames, frame_mask)
        vowel = torch.repeat_interleave(net.vowel_tokens[tokens[0]], durations[0])[None]
        prosody[..., 1] = torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])
        if "pitch" in condition and condition.startswith("teacher"):
            pitch, _ = continuous_pitch(stored["prosody"][:, 0], stored["prosody"][:, 1])
            prosody[0, :, 0] = pitch
            prosody[0, :, 1] = torch.where(torch.maximum(stored["prosody"][:, 1], vowel[0].float()) > 0.5, 2.0, -2.0)
            if "energy" in condition:
                prosody[0, :, 2] = (stored["prosody"][:, 2] - c.energy_mean) / c.energy_scale
        acoustic = net.decode(inner, net.hard_prosody(prosody), frame_mask)
        noise = torch.randn(1, int(lengths[0]) * c.hop, generator=torch.Generator().manual_seed(0))
        pitch = prosody[..., 0]
        if "wobble" in condition:
            pitch = pitch + net.pitch_wobble(pitch.shape, 0.3, 0, pitch.device)
        wave = net.vocoder(acoustic, net.frequency(pitch), lengths, noise=noise)[0].numpy()
    return wave, durations[0].tolist()


def run(limit=None, split="validation"):
    from evaluation import references

    net = network()
    items = list(clips(split, limit=limit))
    rows = [{"id": row["id"], "text": row["text"], "kind": "oracle"} for row, _ in items]
    found = {}
    for condition in CONDITIONS:
        pipeline.log(f"oracle: {condition}, {len(items)} clips")
        waves, sizes = zip(*(speak(net, row, stored, condition) for row, stored in items))
        waves = [np.asarray(wave, np.float32) for wave in waves]
        waves = [wave * min(1.0, 0.99 / np.abs(wave).max()) for wave in waves]
        found[condition] = references.judge(rows, waves, f"oracle-{condition.replace(' ', '-').replace(',', '')}", {"condition": condition, "checkpoint": CHECKPOINT.name, "split": split})
        for record, (row, _), durations, wave in zip(found[condition], items, sizes, waves):
            speech = fake(row, durations, wave)
            record["signal"] |= {"endings": signal.endings(speech), "token pauses": signal.token_pauses(speech), **signal.rhythm(signal.lengths(speech))}
        pipeline.save(f"oracle-{condition.replace(' ', '-').replace(',', '')}", found[condition], {"condition": condition, "split": split}, 0)
    return found


def fake(row, durations, wave):
    from evaluation.qaala import Speech

    empty = np.zeros(sum(durations), np.float32)
    return Speech(wave, wave, np.array(row["tokens"]), np.array(durations), np.zeros(len(durations), int), empty, empty, empty, np.array([0]))
