import json
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tiny_voca import export as E

import model as M
from hadith_tts import phones as P

LISTED = "s ʃ sˤ ħ x θ f t tˤ k q".split()
OFF = float("-inf")


def forms(above):
    ratio = 10 ** (above / 10)
    return {
        "1-no-change": ("none", 0.0, 0.0),
        "2-voicing": ("voicing", OFF, 0.0),
        "3-voicing-in-list": ("voicing in list", OFF, 0.0),
        "4-list": ("list", OFF, 0.0),
        "5-soft": ("voicing in list", -10.0, round(10 * math.log10(1 + 0.9 * ratio), 1)),
        "6-voicing-in-list-noise-up": ("voicing in list", OFF, round(10 * math.log10(1 + ratio), 1)),
        "7-fricatives-noise-up": ("voicing in list", OFF, round(10 * math.log10(1 + ratio), 1), "s ʃ f θ".split()),
    }


class Form(E.Exportable):
    def __init__(self, model, rule, pulses, noise, symbols=LISTED, external_noise=False):
        super().__init__(model, external_noise, optimized=True)
        listed = torch.zeros(model.config.vocab_size, dtype=torch.bool)
        listed[[P.SYMBOL_TO_ID[symbol] for symbol in symbols]] = True
        self.register_buffer("listed", listed, persistent=False)
        self.rule, self.pulse_gain, self.noise_gain = rule, 10 ** (pulses / 20), 10 ** (noise / 20)
        model.prosody_projection.register_forward_pre_hook(lambda module, inputs: setattr(self, "voiced", inputs[0][..., 1] > 0.5))

    def forward(self, tokens, *rest):
        owners, form = E._FrameOwners, self

        class Owners:
            @staticmethod
            def apply(ends, frame):
                form.owner = owners.apply(ends, frame)
                return form.owner

        self.tokens, E._FrameOwners = tokens, Owners
        try:
            return super().forward(tokens, *rest)
        finally:
            E._FrameOwners = owners

    def _vocoder(self, hidden, f0, total, noise):
        hop = self.model.config.hop
        listed = self.listed[self.tokens].gather(1, self.owner)
        chosen = {"none": listed & ~listed, "voicing": ~self.voiced, "list": listed, "voicing in list": listed & ~self.voiced}[self.rule]
        self.chosen, self.in_list = chosen, listed
        sample = torch.arange(hop * total, device=hidden.device)
        chosen = chosen.to(hidden.dtype)
        knots = torch.cat((chosen[:, :1], chosen[:, :-1] * chosen[:, 1:], chosen[:, -1:]), dim=1)
        chosen = (knots[:, :-1, None] * (1 - self.ramp) + knots[:, 1:, None] * self.ramp).reshape(1, -1)
        self.pulse = 1 - chosen * (1 - self.pulse_gain)
        noise = torch.randn_like(chosen) if noise is None else noise.index_select(1, sample)
        return super()._vocoder(hidden, f0, total, noise * (1 + chosen * (self.noise_gain - 1)))

    def _pulses(self, f0):
        return super()._pulses(f0) * self.pulse


def line(sounds):
    tokens = torch.tensor([[P.SYMBOL_TO_ID[symbol] for symbol in (P.BOS, *sounds, ".", P.EOS)]])
    one = lambda value: torch.tensor([value], dtype=torch.float32)
    return tokens, torch.zeros_like(tokens), torch.tensor([0]), one(0.5), one(0.0), one(1.0)


def check(model):
    inputs = line("s a ʃ a h a f a t a m a".split())
    with torch.no_grad():
        usual = E.Exportable(model, external_noise=True, optimized=True).eval()
        audio, durations = usual(*inputs, torch.zeros(1, model.config.hop * model.config.max_frames))
        noise = torch.randn(1, audio.shape[1], generator=torch.Generator().manual_seed(0))
        audio, durations = usual(*inputs, noise)
        same, frames = Form(model, "none", 0.0, 0.0, external_noise=True).eval()(*inputs, noise)
        assert torch.equal(audio, same) and torch.equal(durations, frames), "the form with no change is not equal to the export of tiny-voca"
        silent, frames = Form(model, "list", OFF, 0.0, external_noise=True).eval()(*inputs, torch.zeros_like(noise))
        assert torch.equal(durations, frames)
        hop, ends, checked, kept = model.config.hop, durations[0].cumsum(0).tolist(), 0, 0
        for token, end, length in zip(inputs[0][0].tolist(), ends, durations[0].tolist()):
            inner = silent[0, (end - length + 3) * hop:(end - 3) * hop]
            if P.SYMBOLS[token] in LISTED and length >= 7:
                assert not inner.any(), f"pulses in the muted sound {P.SYMBOLS[token]}"
                checked += 1
            elif P.SYMBOLS[token] in ("a", "m", "h") and length >= 7:
                assert inner.abs().max() > 1e-4, f"no pulses in {P.SYMBOLS[token]}"
                kept += 1
        assert checked >= 3 and kept >= 5, "the test line has too few long sounds"
    return inputs, noise, audio


def main():
    state, out, above = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    model = M.export(state, out / "0-usual.onnx")
    inputs, noise, usual = check(model)
    print("PASS: no change is equal to the tiny-voca export, sample for sample; a listed sound with no noise is silent inside; a, m and h keep their pulses")
    names = list(E.INPUTS)
    feeds = {name: value.numpy() for name, value in zip(names, inputs)}
    axes = {"tokens": {1: "tokens"}, "stress": {1: "tokens"}, "audio": {1: "samples"}, "durations": {1: "tokens"}}
    def onnx(module):
        with torch.no_grad():
            torch.onnx.export(module.eval(), (*inputs, noise), str(out / "check.onnx"), input_names=[*names, "noise"], output_names=list(E.OUTPUTS),
                              dynamic_axes={**axes, "noise": {1: "noise_samples"}}, opset_version=17, do_constant_folding=True, dynamo=False)
        return ort.InferenceSession(str(out / "check.onnx"), providers=["CPUExecutionProvider"]).run(None, {**feeds, "noise": noise.numpy()})

    base = np.abs(onnx(E.Exportable(model, external_noise=True, optimized=True))[0] - usual.numpy()).max()
    peak, steps = usual.abs().max().item(), usual.diff().abs()[0]
    print(f"the export of tiny-voca itself: ONNX and PyTorch differ by {base:.4f} at most, with a peak of {peak:.2f}")
    for name, (rule, pulses, gain, *symbols) in forms(above).items():
        with torch.no_grad():
            form = Form(model, rule, pulses, gain, *symbols, external_noise=True).eval()
            wanted, frames = form(*inputs, noise)
            torch.onnx.export(Form(model, rule, pulses, gain, *symbols).eval(), E.example_inputs(), str(out / f"{name}.onnx"), input_names=names,
                              output_names=list(E.OUTPUTS), dynamic_axes=axes, opset_version=17, do_constant_folding=True, dynamo=False)
        audio, durations = onnx(Form(model, rule, pulses, gain, *symbols, external_noise=True))
        assert (durations == frames.numpy()).all() and np.abs(audio - wanted.numpy()).max() <= 1.5 * base + 1e-5, f"{name}: the ONNX audio is not the PyTorch audio"
        edges = (form.chosen[0, 1:] != form.chosen[0, :-1]).nonzero()[:, 0].tolist()
        near = lambda wave: max((wave.diff().abs()[0, (edge + 1) * 256 - 256:(edge + 1) * 256 + 256].max().item() for edge in edges), default=0.0)
        share = form.chosen.sum().item() / max(form.in_list.sum().item(), 1)
        change = (wanted - usual).abs().max().item()
        assert (change == 0) == (rule == "none"), f"{name}: the rule changes {change}"
        audio, durations = ort.InferenceSession(str(out / f"{name}.onnx"), providers=["CPUExecutionProvider"]).run(None, feeds)
        assert (durations == frames.numpy()).all() and audio.shape[1] == durations.sum() * model.config.hop and np.isfinite(audio).all()
        (out / f"{name}.json").write_text(json.dumps({"state": str(state), "rule": rule, "pulses_db": None if pulses == OFF else pulses,
                                                      "noise_db": gain, "listed": symbols[0] if symbols else LISTED}, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"PASS {name}.onnx: rule {rule}, pulses {'off' if pulses == OFF else f'{pulses} dB'}, noise +{gain} dB; muted frames for each listed frame {share:.2f}; "
              f"largest sample step at the {len(edges)} mute edges {near(wanted):.4f} (same places with no mute {near(usual):.4f}, all audio {steps.max():.4f})")
    (out / "check.onnx").unlink()


if __name__ == "__main__":
    main()
