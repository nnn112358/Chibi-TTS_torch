# Author: @nnn112358
"""chibi-tts / chibi-yomi の公式重みを、TorchScript 4 本（*.pt）に書き出す（初回のみ）。Python 版と C++ 版の両方がこれを読む。

  uv run --no-project --python 3.12 --with torch==2.12.0 --with numpy --with safetensors \\
    python tools/export_torchscript.py --repos ../chibi-src --weights ../chibi-weights

精度は 3 つ。models/（fp32）・models_int8/・models_int4/ に yomi_reader.pt・yomi_accent.pt・tts_encoder.pt・tts_decoder.pt と
config.json・config.tsv（C++ 版用）・words.tsv を置く。
  fp32: 公式 model.safetensors のまま
  int8: torch.ao.quantization.quantize_dynamic（nn.Linear → 重み qint8、入力は実行時に量子化）
  int4: nn.Linear を aten._weight_int4pack_mm_for_cpu に置き換える（重み 4 bit・group 32 の非対称。入力は bf16 にして計算し、
        結果を fp32 に戻す。CPU の int4 行列積は bf16 の入力だけが速く、fp32 の入力では約 40 倍遅い）。
        入力の次元が 32 の倍数で出力の次元が 16 の倍数の層だけ（ほかは fp32 のまま）
どちらの量子化も nn.MultiheadAttention（chibi-yomi が使う）の中は fp32 のまま。

ネットの切り方と入出力は Chibi-TTS_onnx の tools/export_onnx.py と同じ（下のラッパーはそこからのコピー）。
torch.jit.trace で書き出し、書き出しと違う長さ（1・7・150）でも元のモデルと同じ答えになるかを確かめる。
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
GROUP = 32
OUT = {"fp32": "models", "int8": "models_int8", "int4": "models_int4"}
TTS_KEYS = (
    "sample_rate", "hop", "f0_min", "f0_max", "synth_fft", "synth_hop", "noise_fft", "noise_hop",
    "cep_causal", "cep_anti", "noise_cep", "harmonic_limit", "phase_noise", "phase_noise_start",
    "phase_noise_full", "phase_noise_smooth", "max_tokens", "max_frames", "pitch_reference_hz", "voices",
)
YOMI_KEYS = ("chars", "tokens", "moras", "boundaries", "max_chars", "accent_max_moras")


def _run_stack(stack, x, rotary_table, rotate):
    """chibi_tts.model.Stack.forward（パディングマスクなし）。"""
    batch, steps, channels = x.shape
    table = rotary_table(steps, stack.width, x.device)
    for block in stack.blocks:
        attn = block.attention
        qkv = attn.qkv(block.norm1(x)).view(batch, steps, 3, attn.heads, channels // attn.heads)
        q, key, val = qkv.permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rotate(q, table), rotate(key, table), val)
        x = x + attn.out(y.transpose(1, 2).reshape(batch, steps, channels))
        y = block.depthwise(block.norm2(x).transpose(1, 2)).transpose(1, 2)
        x = x + block.project(F.gelu(block.expand(y)))
    return stack.norm(x)


class TtsEncoder(nn.Module):
    """音素列 → 隠れ状態 [1, N, 192] と継続長予測 [1, N, 2]。"""

    def __init__(self, model, rot):
        super().__init__()
        self.model = model
        self.rot = rot

    def forward(self, tokens, stress, voice):
        m = self.model
        hidden = _run_stack(m.encoder, m.tokens(tokens) + m.stress(stress) + m.voices(voice)[:, None], *self.rot)
        dur = m.duration
        x = dur.norm1(F.gelu(dur.conv1(hidden.transpose(1, 2)).transpose(1, 2)))
        x = dur.norm2(F.gelu(dur.conv2(x.transpose(1, 2)).transpose(1, 2)))
        return hidden, dur.out(x)


class TtsDecoder(nn.Module):
    """フレーム展開済み隠れ状態 → 韻律 [1, T, 3]・調波 [1, T, 98]・雑音 [1, T, 36]。"""

    def __init__(self, model, rot):
        super().__init__()
        self.model = model
        self.rot = rot

    def forward(self, frames, position, vowel, voice, pitch_range):
        m = self.model
        x = frames + m.frame_position(position) + m.frame_voices(voice)[:, None]
        hidden = _run_stack(m.prosody_stack, x, *self.rot)

        prosody = m.prosody_head(hidden)
        pitch, voicing, energy = prosody[..., 0], prosody[..., 1], prosody[..., 2]
        voicing = torch.where(vowel, voicing.clamp_min(2.0), voicing)
        voiced = (voicing > 0).to(prosody.dtype)
        mean_pitch = (pitch * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
        pitch = mean_pitch + (pitch - mean_pitch) * pitch_range

        cond = torch.stack((pitch.clamp(-2.0, 1.8), voiced, energy.clamp(-4.5, 3.0)), dim=-1)
        acoustic = _run_stack(m.acoustic_stack, hidden + m.prosody_projection(cond), *self.rot)
        return (
            torch.stack((pitch, voicing, energy), dim=-1),
            m.vocoder.harmonic(acoustic),
            m.vocoder.noise(acoustic),
        )


class YomiReader(nn.Module):
    """文字 ID 列 → 文字特徴 [1, C, 256] と CTC 最尤スロット [1, 6C]。"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, chars):
        m = self.model
        length = chars.shape[1]
        memory = m.encoder(m.embed(chars) + m.pos(torch.arange(length))[None])
        slots = m.expand(memory).view(1, length, m.k, -1) + m.slot.weight[None, None]
        logits = m.out(m.norm(m.slot_encoder(slots.reshape(1, length * m.k, -1))))
        return memory, logits.argmax(-1)


class YomiAccent(nn.Module):
    """モーラ列・文字特徴 → 下がり目・境界・長音（各 [1, U]）。"""

    def __init__(self, model):
        super().__init__()
        self.accent = model.accent

    def forward(self, moras, memory):
        a = self.accent
        hidden = a.norm(a.decoder(a.embed(moras) + a.pos(torch.arange(moras.shape[1]))[None], memory))
        return a.fall(hidden).argmax(-1), a.boundary(hidden).argmax(-1), a.long(hidden).argmax(-1)


class Int4Linear(nn.Module):
    """nn.Linear の重みを group 32 の 4 bit（非対称）にして、CPU の int4 行列積で計算する。"""

    def __init__(self, linear):
        super().__init__()
        w = linear.weight.detach().float()
        n, k = w.shape
        g = w.reshape(n, k // GROUP, GROUP)
        low, high = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
        scale = (high - low).clamp(min=1e-6) / 15
        q = ((g - low) / scale).round().clamp(0, 15).to(torch.int32).reshape(n, k)
        zero = low + scale * 8      # 復元は (q - 8) * scale + zero
        self.register_buffer("packed", torch._convert_weight_to_int4pack_for_cpu(q, 1))
        self.register_buffer("scale_zero", torch.cat((scale.reshape(n, -1, 1), zero.reshape(n, -1, 1)), 2).transpose(0, 1).contiguous().to(torch.bfloat16))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().float().clone())
        self.k, self.n = k, n

    def forward(self, x):
        y = torch._weight_int4pack_mm_for_cpu(x.reshape(-1, self.k).to(torch.bfloat16).contiguous(), self.packed, GROUP, self.scale_zero).float()
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(x.shape[:-1] + (self.n,))


def to_int4(module):
    count = 0
    for name, child in module.named_children():
        if isinstance(child, nn.MultiheadAttention):      # 中の out_proj は重みを直接読まれる。quantize_dynamic も触らない
            continue
        if isinstance(child, nn.Linear) and child.in_features % GROUP == 0 and child.out_features % 16 == 0:      # CPU の int4 行列積の制約
            setattr(module, name, Int4Linear(child))
            count += 1
        else:
            count += to_int4(child)
    return count


def quantize(model, precision):
    if precision == "int8":
        return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    if precision == "int4":
        print("  int4 の nn.Linear:", to_int4(model))
    return model


def check(traced, eager, inputs):
    """書き出した長さと違う長さでも、トレースが eager と同じ答えを出すか。"""
    with torch.no_grad():
        a, b = traced(*inputs), eager(*inputs)
    for x, y in zip(a, b):
        if x.dtype.is_floating_point:
            err = (x - y).abs().max().item()
            assert err < 1e-3, err
        else:
            assert torch.equal(x, y)


def write_config(config, out: Path):
    config = json.loads(json.dumps(config, ensure_ascii=False))      # タプルをリストにそろえる
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    lines = []      # C++ 版が読む config.tsv（Chibi-TTS_ncnn の tools/convert.py と同じ中身と並び）
    for key, value in [(k, config["tts"][k]) for k in (*TTS_KEYS, "symbols")] + [(k, config["yomi"][k]) for k in YOMI_KEYS]:
        lines.append("\t".join([key, *(str(v) for v in (value if isinstance(value, list) else [value]))]))
    (out / "config.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    p = argparse.ArgumentParser(description="chibi-tts / chibi-yomi の公式重みを TorchScript に書き出す")
    p.add_argument("--repos", type=Path, required=True, help="chibi-tts / chibi-yomi の clone 先")
    p.add_argument("--weights", type=Path, required=True, help="tts/・yomi/ の公式重み")
    p.add_argument("--root", type=Path, default=ROOT, help="models/・models_int8/・models_int4/ を置く場所")
    p.add_argument("--precisions", nargs="+", default=list(OUT), choices=list(OUT))
    a = p.parse_args()

    sys.path[:0] = [str(a.repos / "chibi-tts/src"), str(a.repos / "chibi-yomi/src")]
    import chibi_yomi
    from chibi_tts.infer import load
    from chibi_tts.model import rotary_table, rotate
    from chibi_tts.text import SYMBOLS

    torch.backends.mha.set_fastpath_enabled(False)
    rot = (rotary_table, rotate)
    voice = torch.zeros(1, dtype=torch.long)

    for precision in a.precisions:
        print(precision)
        out = a.root / OUT[precision]
        out.mkdir(parents=True, exist_ok=True)
        tts = load(a.weights / "tts")
        reader = chibi_yomi.load(a.weights / "yomi")
        config = {"tts": {k: getattr(tts.config, k) for k in TTS_KEYS} | {"symbols": list(SYMBOLS)}, "yomi": {k: reader.config[k] for k in YOMI_KEYS}}
        tts, yomi = quantize(tts, precision), quantize(reader.model, precision)
        width = yomi.pos.embedding_dim
        nets = {      # 名前: (ラッパー, 長さ n の入力を作る関数)
            "tts_encoder": (TtsEncoder(tts, rot), lambda n: (torch.randint(8, 40, (1, n)), torch.randint(0, 3, (1, n)), voice)),
            "tts_decoder": (TtsDecoder(tts, rot), lambda n: (torch.randn(1, n, 192), torch.rand(1, n, 3), torch.rand(1, n) > 0.5, voice, torch.ones(1))),
            "yomi_reader": (YomiReader(yomi), lambda n: (torch.randint(2, 200, (1, n)),)),
            "yomi_accent": (YomiAccent(yomi), lambda n: (torch.randint(2, 100, (1, n)), torch.randn(1, n + 3, width))),
        }
        with torch.no_grad():
            for name, (module, make) in nets.items():
                module.eval()
                traced = torch.jit.freeze(torch.jit.trace(module, make(23), check_trace=False))
                for n in (1, 7, 150):
                    check(traced, module, make(n))
                traced.save(str(out / f"{name}.pt"))
                print(f"  {name}.pt {(out / f'{name}.pt').stat().st_size / 1e6:.1f} MB")
        write_config(config, out)
        shutil.copyfile(a.weights / "yomi/words.tsv", out / "words.tsv")


if __name__ == "__main__":
    main()
