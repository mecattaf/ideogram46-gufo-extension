#!/usr/bin/env python3
"""Python twins of the ideogram46 host components; writes the CPU fixtures.

Runs on the CPU with the pinned reference environment (torch 2.13 CPU,
transformers 5.23.0, tokenizers 0.23.1, Pillow 12.3.0) and the official
reference code ideogram-oss/ideogram4.6 at
8d4685de27e2ba222dee8c757842c923f4cbb67d. It imports the official submodules
without running the package __init__ (no magic prompt, no moderation client,
no LoRA) and calls the official functions themselves wherever one exists:

  G1 tokenizer   Ideogram4_6Pipeline._tokenize with the snapshot's tokenizer
                 loaded by AutoTokenizer (as the pipeline loads it)
  G2 schedule    get_schedule_for_resolution + make_step_intervals, the loop of
                 Ideogram4_6Pipeline.__call__
  G3 positions   Ideogram4_6Pipeline._build_inputs, ._reference_position_ids,
                 ._decode and ._encode_reference_image (autoencoder stubbed to
                 expose the index permutation), Ideogram4_6MRoPE
  G4 noise       torch.randn on torch.Generator("cpu")
  resize         PIL.Image.resize(..., BICUBIC); _snap_reference_size

Only the tokenizer files are read from the snapshot; no weights are loaded and
no file from the weights repository is written to the output.

usage: host_twin.py --official DIR --model DIR --out DIR [--full DIR]
  --full DIR  also write the complete MRoPE tables (not committed; used by
              the optional ideogram46.host.rope_full check)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import random
import struct
import sys
import types
import unicodedata

import numpy as np


# --------------------------------------------------------------- imports


def import_official(src_root: str):
  """Import the official submodules without ideogram4/__init__.py."""
  for name in ("bitsandbytes", "einops", "cv2"):
    try:
      importlib.import_module(name)
    except ImportError:
      stub = types.ModuleType(name)
      if name == "einops":
        def rearrange(*args, **kwargs):  # never called by the twins
          raise RuntimeError("einops stub")
        stub.rearrange = rearrange
      sys.modules[name] = stub
  pkg = types.ModuleType("ideogram4")
  pkg.__path__ = [os.path.join(src_root, "src", "ideogram4")]
  sys.modules["ideogram4"] = pkg
  pipeline = importlib.import_module("ideogram4.pipeline_ideogram4_6")
  modeling = importlib.import_module("ideogram4.modeling_ideogram4_6")
  scheduler = importlib.import_module("ideogram4.scheduler")
  presets = importlib.import_module("ideogram4.sampler_configs")
  return pipeline, modeling, scheduler, presets


def sha256_bytes(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def f32_bits(x: float) -> str:
  return struct.pack("<f", x).hex()


def write_npy(path: str, array: np.ndarray) -> None:
  np.save(path, np.ascontiguousarray(array), allow_pickle=False)


# ------------------------------------------------------------- G1 prompts


def g1_prompts(rng: random.Random) -> list[dict]:
  """240 prompts of our own text; each entry: prompt, has_references, kind."""
  out: list[dict] = []

  def add(kind, text, refs=False):
    out.append({"kind": kind, "prompt": text, "has_references": refs})

  # 1. JSON captions (40): compact, indented, tabs, unicode, escapes.
  subjects = [
    ("A tin robot reading a newspaper on a park bench.", "MORNING EDITION"),
    ("A neon diner sign glowing over a wet street at night.", "OPEN 24 HOURS"),
    ("A hand-painted bakery window with loaves on display.", "Fresh Bread Daily"),
    ("A vintage travel poster of a mountain railway.", "VISIT THE ALPS"),
    ("A chalkboard menu outside a small coffee shop.", "Espresso $3.50"),
    ("A retro arcade cabinet with a pixel-art title screen.", "INSERT COIN"),
    ("A botanical illustration of a fern with Latin labels.", "Polypodium vulgare"),
    ("A protest banner held above a crowd in the rain.", "WATER IS LIFE"),
    ("A birthday cake with icing letters on a wooden table.", "Happy 30th, Sam!"),
    ("A minimalist book cover with a single paper boat.", "The Quiet Harbor"),
  ]
  palettes = [["#1B1B2F", "#162447", "#E43F5A"], ["#FF6B35", "#F7C59F", "#004E89"],
              ["#2B2D42", "#8D99AE", "#EDF2F4", "#EF233C"], []]
  for i in range(40):
    desc, title = subjects[i % len(subjects)]
    cap = {
      "high_level_description": desc,
      "style_description": {
        "aesthetics": rng.choice(["moody, cinematic", "bright, playful", "clean, editorial",
                                  "warm, nostalgic"]),
        "lighting": rng.choice(["golden hour", "soft overcast light", "hard flash",
                                "neon rim light"]),
        "medium": rng.choice(["photograph", "illustration", "3D render"]),
        "art_style": rng.choice(["flat vector", "gouache", "risograph print"]),
      },
      "compositional_deconstruction": {
        "background": "A plain backdrop with a subtle gradient.",
        "elements": [
          {"type": "text", "text": title, "desc": "large bold lettering at the top"},
          {"type": "obj", "desc": desc},
        ],
      },
    }
    pal = palettes[i % len(palettes)]
    if pal:
      cap["style_description"]["color_palette"] = pal
    if i % 4 == 0:
      text = json.dumps(cap, ensure_ascii=False)
    elif i % 4 == 1:
      text = json.dumps(cap, ensure_ascii=False, indent=2)
    elif i % 4 == 2:
      text = json.dumps(cap, ensure_ascii=False, indent="\t")
    else:
      text = json.dumps(cap, ensure_ascii=True, indent=4)  # \\uXXXX escapes
    if i in (5, 17, 29):
      text = text.replace("lettering", "lettering with \\\"quotes\\\" and a \\\\ slash")
    if i in (7, 21):
      text = text + "\n"
    if i in (9, 33):
      text = "  " + text
    if i in (11, 37):
      text = text.replace(title, title + " \u2014 caf\u00e9 \u00fcber \u00e5")
    add("json", text)

  # 2. Plain English (40): contractions, case, numbers, punctuation, code.
  plain = [
    "a cat wearing a tiny top hat",
    "A watercolor fox sleeping under a maple tree, autumn leaves falling",
    "it's the dog's ball, isn't it? they're sure we'll find it, I'd say",
    "IT'S LOUD IN HERE, ISN'T IT? THEY'RE YELLING AND WE'LL LEAVE",
    "It'S mIxEd CaSe'S tEsT, wE'Ll SeE, i'M sUrE, yOu'Ve GoT iT, sHe'D kNoW",
    "a poster that says \"SALE 50% OFF\" in red letters",
    "the year 1999, 2024 and 1234567890 written in bold digits",
    "pi is 3.14159265358979 and e is 2.71828; 1,000,000 people attended",
    "email me at hello@example.com or visit https://example.org/path?q=1&x=2",
    "#sunset #beach @photographer :) ;-) <3",
    "def main(): return [x**2 for x in range(10)]  # list comprehension",
    "SELECT name, age FROM users WHERE age > 21 ORDER BY name;",
    "Wow!!! Really??? No way... yes way!?!",
    "----==== ****** ~~~~~ ^^^^^ ||||| ////",
    "a     b      c       d",
    "trailing spaces after this sentence     ",
    "     leading spaces before this sentence",
    "rock'n'roll legends at the 'old' theatre",
    "a 3D-rendered, high-resolution, ultra-detailed close-up of a dew-covered spider web",
    "A minimal logo: the letters A B C inside a circle",
    "Q&A: What's 2+2? A: 4. What's 10/3? A: 3.333...",
    "(parentheses) [brackets] {braces} <angles>",
    "a sign reading 'NO PARKING 8AM-6PM MON-FRI'",
    "the quick brown fox jumps over the lazy dog " * 3,
    "x",
    "a",
    "!",
    "123",
    "a b",
    "Hello, World!",
    "an oil painting of a lighthouse during a storm, waves crashing, dramatic sky",
    "studio photo of a red sneaker on a white background, soft shadow",
    "comic panel with a speech bubble saying 'WAIT FOR ME!'",
    "street view of a Tokyo alley at night with glowing lanterns",
    "an isometric pixel art island with a tiny castle",
    "close-up macro of a bee on a lavender flower",
    "a menu: soup $4.99, salad $6.50, steak $24.00",
    "cyberpunk city skyline, flying cars, rain, reflections, 8k",
    "flat illustration of three friends having a picnic",
    "a typographic poster with the word HELLO repeated in different fonts",
  ]
  for p in plain:
    add("plain", p)

  # 3. CJK (20).
  cjk = [
    "\u4e00\u53ea\u732b\u6234\u7740\u5c0f\u793c\u5e3d",  # Chinese
    "\u6d77\u62a5\u4e0a\u5199\u7740\u201c\u5f00\u4e1a\u5927\u5409\u201d\u56db\u4e2a\u5927\u5b57",
    "\u5bcc\u58eb\u5c71\u3068\u685c\u306e\u98a8\u666f\u3001\u65e5\u672c\u306e\u6625",  # Japanese
    "\u30e9\u30fc\u30e1\u30f3\u5c4b\u306e\u770b\u677f\u300c\u3046\u307e\u3044\u300d",
    "\uce74\ud398\uc758 \uac04\ud310\uc5d0 \u201c\ucee4\ud53c \ud55c \uc794\u201d\uc774\ub77c\uace0 \uc4f0\uc5ec \uc788\ub2e4",  # Korean
    "\u4e2d\u6587 English \u65e5\u672c\u8a9e mixed \ud55c\uad6d\uc5b4 text",
    "\uff21\uff22\uff23\uff11\uff12\uff13\uff01\uff1f",  # fullwidth
    "\u3010\u91cd\u8981\u3011\u300a\u6807\u9898\u300b\uff08\u62ec\u53f7\uff09",
    "\u6c49\u5b57 \u6f22\u5b57 \u7e41\u9ad4 \u7b80\u4f53",
    "\u3072\u3089\u304c\u306a \u30ab\u30bf\u30ab\u30ca \uff76\uff80\uff76\uff85",  # halfwidth kana
    "\u6625\u7720\u4e0d\u89c9\u6653\uff0c\u5904\u5904\u95fb\u557c\u9e1f\u3002",
    "\u9f8d\u9cf3\u5448\u7965 \u798f\u7984\u58fd",
    "\u5317\u4eac 2026 \u5e74 12 \u6708 22 \u65e5",
    "\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343\u4e07",
    "\uc548\ub155\ud558\uc138\uc694 \uc138\uacc4",
    "\u3053\u3093\u306b\u3061\u306f\u3001\u4e16\u754c\uff01",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01Hello\uff0cworld\uff01",
    "\U00020000\U00020001\U0002A700 rare CJK extension characters",
    "\u3000\u5168\u89d2\u7a7a\u683c\u3000\u5728\u8fd9\u91cc\u3000",
    "\u7ea2\u8272\u7684\u706f\u7b3c\u6302\u5728\u53e4\u8001\u7684\u8857\u9053\u4e0a\uff0c\u591c\u666f",
  ]
  for p in cjk:
    add("cjk", p)

  # 4. Emoji (20).
  emoji = [
    "\U0001F600", "a happy face \U0001F600 and a cat \U0001F431",
    "\U0001F468\u200d\U0001F469\u200d\U0001F467\u200d\U0001F466 family",  # ZWJ
    "\U0001F44D\U0001F3FB\U0001F44D\U0001F3FC\U0001F44D\U0001F3FD\U0001F44D\U0001F3FE\U0001F44D\U0001F3FF",
    "\U0001F1EF\U0001F1F5\U0001F1FA\U0001F1F8\U0001F1EB\U0001F1F7 flags",
    "1\ufe0f\u20e3 2\ufe0f\u20e3 #\ufe0f\u20e3 keycaps",
    "\u2764\ufe0f\u2764\u2665\ufe0f", "\U0001F3F3\ufe0f\u200d\U0001F308 rainbow flag",
    "a pizza \U0001F355 poster with \U0001F525 hot \U0001F525 deals",
    "\U0001F680\U0001F680\U0001F680\U0001F680\U0001F680",
    "\U0001F9D1\u200d\U0001F4BB coder at a desk",
    "\u2600\ufe0f\u2601\ufe0f\u2614\u26c4", "emoji at the end \U0001F389",
    "\U0001F389 emoji at the start", "mid\U0001F30Dword",
    "\U0001FAE0\U0001FAE1\U0001FAE2 newer emoji", "\u263a \u263a\ufe0e \u263a\ufe0f",
    "\U0001F469\U0001F3FD\u200d\U0001F52C scientist",
    "arrows \u2190\u2191\u2192\u2193 \u21d2 \u27a1\ufe0f",
    "\U0001F4AF\U0001F4AF % done",
  ]
  for p in emoji:
    add("emoji", p)

  # 5. Combining marks and normalisation (20).
  comb = [
    "cafe\u0301 au lait",  # decomposed e-acute -> NFC
    "caf\u00e9 au lait",  # precomposed
    "A\u030a ngstr\u00f6m \u212b sign and \u2126 ohm",  # singletons
    "Vi\u1ec7t Nam ti\u00ea\u0301ng vi\u00ea\u0323t",  # Vietnamese mixed forms
    "\u1100\u1161\u11a8 decomposed hangul jamo",
    "z\u0335\u0321\u031b\u0327a\u0336\u0328l\u0337\u0322g\u0338o\u0334\u0322 text",  # zalgo
    "\u0915\u094d\u0937 \u0939\u093f\u0928\u094d\u0926\u0940 Devanagari",
    "\u0627\u0644\u0639\u064e\u0631\u064e\u0628\u0650\u064a\u064e\u0651\u0629 Arabic with harakat",
    "\u05e9\u05b8\u05c1\u05dc\u05d5\u05b9\u05dd Hebrew with niqqud",
    "\u0301 a lone combining mark at the start",
    "o\u0308\u0304 stacked marks", "\uf900\uf901 CJK compatibility ideographs",
    "\u00c5 vs A\u030a vs \u212b", "\u1e9b\u0323 long s with dots",
    "n\u0303 vs \u00f1 in Espa\u00f1a and Espan\u0303a",
    "A\u0308\u0301\u0323 many marks on A", "\u2460\u2461\u2462 circled digits",
    "\ufb01 ligature fi and \ufb02 fl", "\u00bd \u2153 \u00bc fractions",
    "e\u0301e\u0301e\u0301e\u0301e\u0301",
  ]
  for p in comb:
    add("combining", p)

  # 6. Whitespace (30).
  ws = [
    "two  spaces", "three   spaces", "tab\there", "tabs\t\t\tthree", "newline\nhere",
    "two newlines\n\nhere", "crlf\r\nline", "cr only\rline", "mixed \t \n \r\n end",
    "trailing newline\n", "\nleading newline", "\n\n\n", "   ", "\t",
    "nbsp\u00a0between", "ideographic\u3000space", "en\u2002space em\u2003space",
    "vertical\vtab", "form\ffeed", "next\u0085line", "line\u2028separator",
    "para\u2029separator", "zero\u200bwidth", "bom\ufeffinside", "thin\u2009space",
    "narrow\u202fnbsp", "ogham\u1680space", "spaces then newline   \nnext",
    "newline then spaces\n   next", "a \n\t\u00a0\u3000 b",
  ]
  for p in ws:
    add("whitespace", p)

  # 7. Special-token spellings (30).
  sp = [
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "text <|im_start|> inside",
    "<|im_end|><|im_start|>", "<|im_start", "<|im_start|", "<im_start>",
    "<|IM_START|>", "<|<|im_end|>|>", "<<|im_start|>>", "<think>reasoning</think>",
    "<tool_call>{\"name\": \"x\"}</tool_call>", "<|fim_prefix|>a<|fim_middle|>b<|fim_suffix|>",
    "<|vision_start|><|image_pad|><|vision_end|>", "<|image_pad|><|image_pad|><|image_pad|>",
    " <|box_start|> spaced <|box_end|> ", "<|quad_start|><|quad_end|>",
    "<|object_ref_start|>cat<|object_ref_end|>", "<|video_pad|>x<|vision_pad|>",
    "<|repo_name|>r<|file_sep|>f", "<tool_response>ok</tool_response>",
    "<|im_start|>user\nnested template<|im_end|>", "<|endoftext|><|endoftext|>",
    "a<|im_end|>b", "\u00e9<|im_end|>\u0301", "<|", "|>", "<||>",
    "<|im_start|>assistant\n",
  ]
  for p in sp:
    add("special", p)

  # 8. Misc (36): scripts, symbols, apostrophes, folding, controls, repeats.
  misc = [
    "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440", "\u0393\u03b5\u03b9\u03ac \u03c3\u03bf\u03c5 \u039a\u03cc\u03c3\u03bc\u03b5",
    "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e0a\u0e32\u0e27\u0e42\u0e25\u0e01 Thai",
    "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645", "\u10d2\u10d0\u10db\u10d0\u10e0\u10ef\u10dd\u10d1\u10d0 Georgian",
    "\u0531\u0562\u0563 Armenian \u0561\u0562\u0563", "\u1200\u1208\u121d Ethiopic",
    "\u221e \u2211 \u222b \u221a \u2248 \u2260 \u2264 \u2265", "\u20ac \u00a3 \u00a5 \u20b9 \u20bf $ \u00a2",
    "it\u2019s curly and it\u2018s backwards", "it\u017f long s and IT'S", "\u212a kelvin and k",
    "\u0130stanbul \u0131 dotless", "control\x01char\x02here", "nul\x00inside",
    "a" * 300, "!" * 200, "." * 129, "ab" * 150, "\U0001F600" * 40,
    "supercalifragilisticexpialidocious" * 5, "0123456789" * 20,
    "\u00e9" * 100, "x y " * 100, "Mixed\u0410\u0412C Latin-Cyrillic homoglyphs",
    "\U0001D400\U0001D401\U0001D402 math bold", "\u2163 roman numeral four",
    "\u2018quoted\u2019 \u201cdouble\u201d \u00abguillemets\u00bb",
    "CamelCaseWordsTogether",
    "\U0001F600\u0301 emoji with mark", "\U00031350 a recent CJK extension letter",
    "\U0001E5D0\U0001E5D1 recent script letters",
  ]
  for p in misc:
    add("misc", p)

  # Reference-image template variant (no assistant tag), 4 prompts.
  for p in ["replace the sky in image 1 with a starry night",
            "put the cat from image 2 on the sofa in image 1",
            "\u628a\u56fe1\u4e2d\u7684\u5929\u7a7a\u6539\u6210\u591c\u7a7a",
            "{\"edit\": \"make the sign in image 1 say CLOSED\"}"]:
    add("references", p, refs=True)

  assert len(out) == 236, (len(out), __import__("collections").Counter(o["kind"] for o in out))
  return out


def long_prompts(tokenize) -> list[dict]:
  """A prompt of exactly 2048 tokens with the template, and one of 2049."""
  unit = " cat"
  base = "A long caption:"
  n = 1
  while True:
    ids = tokenize(base + unit * n)
    if len(ids) >= 2048:
      break
    n += 1
  # The unit is one token, so this lands exactly on 2048.
  exact = base + unit * n
  assert len(tokenize(exact)) == 2048, len(tokenize(exact))
  over = exact + unit
  assert len(tokenize(over)) == 2049
  # A JSON-ish long prompt that is rejected: about 2,600 tokens.
  long_json = json.dumps({"high_level_description": "a crowded market " * 600})
  return [
    {"kind": "long", "prompt": exact, "has_references": False},
    {"kind": "long", "prompt": over, "has_references": False},
    {"kind": "long", "prompt": long_json, "has_references": False},
    {"kind": "long", "prompt": "word " * 1000, "has_references": False},
  ]


def gen_g1(pipeline_mod, model_dir: str, out_dir: str) -> dict:
  import tokenizers
  import transformers
  from transformers import AutoTokenizer

  tok = AutoTokenizer.from_pretrained(model_dir, subfolder="tokenizer")
  raw = tokenizers.Tokenizer.from_file(os.path.join(model_dir, "tokenizer", "tokenizer.json"))
  pipe = pipeline_mod.Ideogram4_6Pipeline.__new__(pipeline_mod.Ideogram4_6Pipeline)
  pipe.text_tokenizer = tok
  pipe.config = pipeline_mod.Ideogram4_6PipelineConfig()

  def official(prompt, has_refs):
    try:
      ids, n = pipe._tokenize(prompt, add_generation_prompt=not has_refs)
      return [int(i) for i in ids.tolist()], None
    except ValueError as e:
      return None, str(e)

  def template(prompt, has_refs):
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
    if not has_refs:
      text += "<|im_start|>assistant\n"
    return text

  rng = random.Random(46)
  prompts = g1_prompts(rng)
  prompts += long_prompts(lambda p: tok(template(p, False), add_special_tokens=False)["input_ids"])
  assert len(prompts) == 240, len(prompts)
  cases = []
  raw_disagree = 0
  for i, p in enumerate(prompts):
    ids, err = official(p["prompt"], p["has_references"])
    raw_ids = raw.encode(template(p["prompt"], p["has_references"]), add_special_tokens=False).ids
    full = tok(template(p["prompt"], p["has_references"]), add_special_tokens=False)["input_ids"]
    if raw_ids != full:
      raw_disagree += 1
    case = {"id": i, "kind": p["kind"], "has_references": p["has_references"],
            "prompt": p["prompt"]}
    if ids is None:
      case["rejected"] = True
      case["token_count"] = len(full)
    else:
      case["ids"] = ids
    cases.append(case)
  fixture = {
    "format": "ideogram46-host-fixture/1",
    "gate": "G1",
    "source": {
      "official": "ideogram-oss/ideogram4.6@8d4685de27e2ba222dee8c757842c923f4cbb67d "
                  "Ideogram4_6Pipeline._tokenize",
      "tokenizer": "AutoTokenizer.from_pretrained(<snapshot>, subfolder='tokenizer')",
      "tokenizer_json_sha256": sha256_bytes(open(os.path.join(
        model_dir, "tokenizer", "tokenizer.json"), "rb").read()),
      "transformers": transformers.__version__,
      "tokenizers": tokenizers.__version__,
      "raw_tokenizers_disagreements": raw_disagree,
    },
    "max_text_tokens": 2048,
    "cases": cases,
  }
  path = os.path.join(out_dir, "g1_tokenizer.json")
  with open(path, "w", encoding="utf-8") as f:
    json.dump(fixture, f, ensure_ascii=True, separators=(",", ":"))
  return {"cases": len(cases), "rejected": sum(1 for c in cases if c.get("rejected")),
          "ids": sum(len(c.get("ids", [])) for c in cases), "raw_disagree": raw_disagree}


# ---------------------------------------------------------- G2 schedule


def gen_g2(scheduler_mod, presets_mod, out_dir: str) -> dict:
  import torch

  preset = presets_mod.PRESETS_4_6["V4_6_TURBO_12"]
  sizes = [(1024, 1024, 12), (512, 512, 12), (1344, 1344, 12), (1664, 928, 12),
           (928, 1664, 12), (1024, 1024, 2), (2048, 2048, 28)]
  cases = []
  for (w, h, n) in sizes:
    # Exactly the loop of Ideogram4_6Pipeline.__call__ (on the CPU).
    schedule = scheduler_mod.get_schedule_for_resolution(
      (h, w), known_mean=preset.mu, std=preset.std, alpha=preset.alpha)
    step_intervals = scheduler_mod.make_step_intervals(n)
    pairs = []
    for i in range(n - 1, -1, -1):
      t_val = float(schedule(step_intervals[i + 1].unsqueeze(0)).item())
      s_val = float(schedule(step_intervals[i].unsqueeze(0)).item())
      pairs.append([t_val, s_val])
    bounds = [float(schedule(step_intervals[i].unsqueeze(0)).item()) for i in range(n + 1)]
    cases.append({
      "width": w, "height": h, "steps": n, "mean": schedule.mean,
      "linspace_f32_bits": [f32_bits(float(v)) for v in step_intervals.tolist()],
      "boundaries": bounds,
      "boundaries_f32_bits": [f32_bits(v) for v in bounds],
      "pairs": pairs,
    })
  ndtri_p = [1e-300, 1e-100, 1e-20, 1e-10, 1e-5, 1e-3, 0.02, 0.02425, 0.025, 0.05, 0.1,
             0.25, 1 / 3, 0.5, 0.6, 0.75, 0.9, 0.97, 0.97575, 0.98, 0.999, 1 - 1e-10,
             1 - 2 ** -53]
  ndtri_p += [float(v) for v in torch.linspace(0.0, 1.0, 13, dtype=torch.float32)[1:-1]]
  nd = torch.special.ndtri(torch.tensor(ndtri_p, dtype=torch.float64)).tolist()
  fixture = {
    "format": "ideogram46-host-fixture/1",
    "gate": "G2",
    "source": "ideogram-oss/ideogram4.6@8d4685de scheduler.get_schedule_for_resolution, "
              "make_step_intervals and the Ideogram4_6Pipeline.__call__ loop; preset "
              "V4_6_TURBO_12; torch " + torch.__version__ + " CPU",
    "preset": {"mu": preset.mu, "std": preset.std, "alpha": preset.alpha},
    "cases": cases,
    "ndtri": [{"p": p, "x": x} for p, x in zip(ndtri_p, nd)],
    # TensorFold's fixture (RESEARCH 3.4), 1024x1024 at 12 steps.
    "tensorfold": {"pair0": [0.00012339458, 0.008939370], "pair11": [0.8198251, 0.9994472]},
  }
  with open(os.path.join(out_dir, "g2_schedule.json"), "w") as f:
    json.dump(fixture, f, indent=1)
  return {"cases": len(cases)}


# ------------------------------------------------------ G3 positions etc.


class _Cfg:
  in_channels = 128


class _Transformer:
  config = _Cfg()


def _fake_pipeline(pipeline_mod, n_text_by_prompt, ref_grids):
  import torch

  pipe = pipeline_mod.Ideogram4_6Pipeline.__new__(pipeline_mod.Ideogram4_6Pipeline)
  pipe.config = pipeline_mod.Ideogram4_6PipelineConfig()
  pipe.device = torch.device("cpu")
  pipe.dtype = torch.float32
  pipe.conditional_transformer = _Transformer()
  pipe._tokenize = lambda prompt, add_generation_prompt: (
    torch.arange(n_text_by_prompt[prompt], dtype=torch.long) + 1, n_text_by_prompt[prompt])

  def encode_refs(images):
    if not images:
      return None, []
    grids = ref_grids
    n = sum(gh * gw for gh, gw in grids)
    return torch.zeros(n, 512, dtype=torch.float32), list(grids)

  pipe._encode_reference_images = encode_refs
  return pipe


def gen_g3(pipeline_mod, modeling_mod, out_dir: str, full_dir: str | None) -> dict:
  import torch
  from PIL import Image

  g3_dir = os.path.join(out_dir, "g3")
  os.makedirs(g3_dir, exist_ok=True)
  rope = modeling_mod.Ideogram4_6MRoPE(
    head_dim=4608 // 18, base=modeling_mod.Ideogram4_6Config().rope_theta,
    mrope_section=modeling_mod.Ideogram4_6Config().mrope_section)
  inv_freq = rope.inv_freq.detach().clone()

  layouts = [
    # name, n_text, (width, height), reference grids (grid_h, grid_w)
    ("t2i_256", 7, (256, 256), []),
    ("t2i_1024", 37, (1024, 1024), []),
    ("t2i_1664x928", 1300, (1664, 928), []),
    ("ref1_1024", 20, (1024, 1024), [(32, 32)]),
    ("ref2_768x512", 15, (768, 512), [(24, 16), (20, 32)]),
    ("ref10_512", 50, (512, 512), [(8, 8), (16, 9), (9, 16), (12, 12), (8, 24), (24, 8),
                                   (10, 10), (16, 16), (8, 11), (31, 8)]),
  ]
  cases = []
  rng = np.random.default_rng(46)
  for name, n_text, (w, h), grids in layouts:
    pipe = _fake_pipeline(pipeline_mod, {name: n_text}, grids)
    refs = [[object()] * len(grids)] if grids else [[]]
    inputs = pipe._build_inputs([name], refs, height=h, width=w)
    pos = inputs["position_ids"][0].to(torch.int32).numpy()
    seg = inputs["segment_ids"][0].to(torch.int32).numpy()
    ind = inputs["indicator"][0].to(torch.int32).numpy()
    write_npy(os.path.join(g3_dir, f"{name}.positions.npy"), pos)
    write_npy(os.path.join(g3_dir, f"{name}.segments.npy"), seg)
    write_npy(os.path.join(g3_dir, f"{name}.indicators.npy"), ind)
    # MRoPE tables of the official module, on the CPU.
    cos, sin = rope(inputs["position_ids"])
    cos = cos[0].numpy().astype(np.float32)
    sin = sin[0].numpy().astype(np.float32)
    rows_total = cos.shape[0]
    pick = set(range(min(16, rows_total)))
    pick |= set(range(max(0, rows_total - 16), rows_total))
    cond = inputs["cond_len"]
    pick |= set(range(max(0, n_text - 4), min(rows_total, n_text + 4)))
    pick |= set(range(max(0, cond - 4), min(rows_total, cond + 4)))
    pick |= set(int(x) for x in rng.choice(rows_total, size=min(16, rows_total), replace=False))
    rows = np.array(sorted(pick), dtype=np.int32)
    write_npy(os.path.join(g3_dir, f"{name}.rope_rows.npy"), rows)
    write_npy(os.path.join(g3_dir, f"{name}.rope_cos.npy"), cos[rows])
    write_npy(os.path.join(g3_dir, f"{name}.rope_sin.npy"), sin[rows])
    if full_dir:
      os.makedirs(full_dir, exist_ok=True)
      write_npy(os.path.join(full_dir, f"{name}.rope_cos.npy"), cos)
      write_npy(os.path.join(full_dir, f"{name}.rope_sin.npy"), sin)
    cases.append({
      "name": name, "n_text": n_text, "width": w, "height": h,
      "reference_grids": [list(g) for g in grids], "cond_len": int(cond),
      "total": int(pos.shape[0]), "rope_rows": int(rows.shape[0]),
      "positions_sha256": sha256_bytes(pos.astype("<i4").tobytes()),
      "rope_cos_sha256": sha256_bytes(cos.astype("<f4").tobytes()),
      "rope_sin_sha256": sha256_bytes(sin.astype("<f4").tobytes()),
    })

  # Output pack maps through the official _decode (decoder stubbed to capture
  # its input): packed values are their own flat indices, so the captured
  # latent holds, at each latent element, the packed index it came from.
  captured = {}

  class _Decoder:
    def __call__(self, z):
      captured["z"] = z.clone()
      return torch.zeros(z.shape[0], 3, 1, 1)

  class _AE:
    decoder = _Decoder()

  pack_cases = []
  for name, gh, gw in [("out_4x3", 4, 3), ("out_64x64", 64, 64), ("out_58x104", 58, 104)]:
    pipe = _fake_pipeline(pipeline_mod, {}, [])
    pipe.dtype = torch.float64
    pipe.autoencoder = _AE()
    pipe.latent_scale = torch.ones(128, dtype=torch.float64)
    pipe.latent_shift = torch.zeros(128, dtype=torch.float64)
    n = gh * gw * 128
    z = torch.arange(n, dtype=torch.float64).view(1, gh * gw, 128)
    pipe._decode(z, grid_h=gh, grid_w=gw)
    lat = captured["z"].reshape(-1).to(torch.int64).numpy()  # lat[q] = packed index
    pmap = np.empty(n, dtype=np.int32)
    pmap[lat] = np.arange(n, dtype=np.int32)  # map[packed] = latent index
    entry = {"name": name, "grid_h": gh, "grid_w": gw,
             "sha256": sha256_bytes(pmap.astype("<i4").tobytes())}
    if n <= 4096:
      write_npy(os.path.join(g3_dir, f"{name}.packmap.npy"), pmap)
      entry["file"] = f"g3/{name}.packmap.npy"
    pack_cases.append(entry)

  # Reference pack maps and the tiled latent statistics through the official
  # _encode_reference_image (encoder stubbed to return index-coded moments).
  class _Encoder:
    def __init__(self):
      self.mode = "index"

    def __call__(self, x):
      _, _, H, W = x.shape
      lh, lw = H // 8, W // 8
      if self.mode == "index":
        mean = torch.arange(32 * lh * lw, dtype=torch.float64).view(1, 32, lh, lw)
      else:
        mean = torch.zeros(1, 32, lh, lw, dtype=torch.float64)
      return torch.cat([mean, torch.zeros_like(mean)], dim=1)

  class _AE2:
    encoder = _Encoder()

  ref_cases = []
  tiled_index = None
  for name, gh, gw in [("ref_2x3", 2, 3), ("ref_32x32", 32, 32), ("ref_20x32", 20, 32),
                       ("ref_31x8", 31, 8)]:
    pipe = _fake_pipeline(pipeline_mod, {}, [])
    pipe.dtype = torch.float64
    pipe.autoencoder = _AE2()
    pipe.latent_shift = torch.zeros(128, dtype=torch.float32)
    pipe.latent_scale = torch.ones(128, dtype=torch.float32)
    image = Image.new("RGB", (gw * 32, gh * 32))
    pipe.autoencoder.encoder.mode = "index"
    z, grid = pipe._encode_reference_image(image)
    assert tuple(grid) == (gh, gw)
    rmap = z.reshape(-1).to(torch.int64).numpy().astype(np.int32)
    entry = {"name": name, "grid_h": gh, "grid_w": gw,
             "sha256": sha256_bytes(rmap.astype("<i4").tobytes())}
    if rmap.size <= 4096:
      write_npy(os.path.join(g3_dir, f"{name}.refmap.npy"), rmap)
      entry["file"] = f"g3/{name}.refmap.npy"
    ref_cases.append(entry)
    # Tiling of the latent statistics: with zero latents and shift = slot
    # index (scale 1), every packed slot holds -(index of its statistic).
    pipe.autoencoder.encoder.mode = "zero"
    pipe.latent_shift = torch.arange(128, dtype=torch.float32)
    z0, _ = pipe._encode_reference_image(image)
    idx = (-z0).to(torch.int64).numpy()
    assert np.all(idx == idx[0][None, :])
    if tiled_index is None:
      tiled_index = idx[0]
    assert np.all(idx[0] == tiled_index)

  fixture = {
    "format": "ideogram46-host-fixture/1",
    "gate": "G3",
    "source": "ideogram-oss/ideogram4.6@8d4685de Ideogram4_6Pipeline._build_inputs, "
              "_reference_position_ids, _decode, _encode_reference_image (autoencoder "
              "stubbed), Ideogram4_6MRoPE; torch " + torch.__version__ + " CPU",
    "inv_freq_f32_bits": [f32_bits(float(v)) for v in inv_freq.tolist()],
    "layouts": cases,
    "output_pack_maps": pack_cases,
    "reference_pack_maps": ref_cases,
    # Reference-token statistic slots: tiled[j] = stats[reference_stat_index[j]].
    "reference_stat_index": [int(v) for v in tiled_index],
  }
  with open(os.path.join(out_dir, "g3_positions.json"), "w") as f:
    json.dump(fixture, f, indent=1)
  return {"layouts": len(cases), "pack": len(pack_cases), "ref": len(ref_cases)}


# --------------------------------------------------------------- G4 noise


def gen_g4(out_dir: str) -> dict:
  import torch

  cases = []
  for seed in (0, 42, 46):
    for shape in ((1, 1024, 128), (1, 4096, 128)):
      g = torch.Generator("cpu").manual_seed(seed)
      z = torch.randn(shape, dtype=torch.float32, generator=g)
      arr = z.numpy().reshape(-1).astype("<f4")
      cases.append({"seed": seed, "shape": list(shape), "sha256": sha256_bytes(arr.tobytes()),
                    "head_bits": [f32_bits(float(v)) for v in arr[:16]],
                    "tail_bits": [f32_bits(float(v)) for v in arr[-16:]]})
  for seed, count in ((7, 1000), (3, 17), (5, 10)):
    g = torch.Generator("cpu").manual_seed(seed)
    arr = torch.randn(count, dtype=torch.float32, generator=g).numpy().astype("<f4")
    cases.append({"seed": seed, "shape": [count], "sha256": sha256_bytes(arr.tobytes()),
                  "head_bits": [f32_bits(float(v)) for v in arr[:16]],
                  "tail_bits": [f32_bits(float(v)) for v in arr[-16:]]})
  fixture = {
    "format": "ideogram46-host-fixture/1",
    "gate": "G4",
    "source": "torch.randn(shape, dtype=float32, generator=torch.Generator('cpu')"
              ".manual_seed(seed)); torch " + torch.__version__,
    "cpu_capability": torch.backends.cpu.get_cpu_capability(),
    "machine": platform.machine(),
    "cases": cases,
  }
  with open(os.path.join(out_dir, "g4_noise.json"), "w") as f:
    json.dump(fixture, f, indent=1)
  return {"cases": len(cases), "cpu_capability": fixture["cpu_capability"]}


# ----------------------------------------------------------------- resize


def synthetic_rgb(width: int, height: int) -> np.ndarray:
  """Deterministic test picture; tests/host/resize_test.cpp builds the same."""
  y, x = np.mgrid[0:height, 0:width].astype(np.uint32)
  out = np.empty((height, width, 3), dtype=np.uint8)
  for c in range(3):
    h = (x * np.uint32(73856093)) ^ (y * np.uint32(19349663)) ^ np.uint32(83492791 * (c + 1))
    h ^= h >> np.uint32(13)
    h *= np.uint32(0x5bd1e995)
    h ^= h >> np.uint32(15)
    noise = (h & np.uint32(255)).astype(np.int64)
    grad = ((x * (c + 1) * 3 + y * (3 - c) * 2) & 255).astype(np.int64)
    block = (((x // 7) + (y // 5)) % 2 * 255).astype(np.int64)
    sel = (x + y + c) % 3
    v = np.where(sel == 0, noise, np.where(sel == 1, grad, block))
    out[:, :, c] = v.astype(np.uint8)
  return out


def gen_resize(pipeline_mod, out_dir: str) -> dict:
  import PIL
  from PIL import Image

  cfg = pipeline_mod.Ideogram4_6PipelineConfig()
  rdir = os.path.join(out_dir, "resize")
  os.makedirs(rdir, exist_ok=True)
  cases = []
  specs = [((77, 45), (64, 32)), ((100, 100), (32, 32)), ((45, 77), (96, 160)),
           ((517, 389), None), ((1000, 700), None), ((300, 2000), None),
           ((4500, 4000), None), ((5000, 1000), None)]
  for (w, h), target in specs:
    src = synthetic_rgb(w, h)
    snapped = pipeline_mod._snap_reference_size(cfg, (w, h))
    if target is None:
      target = snapped
    img = Image.fromarray(src, "RGB").resize(target, Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.uint8)
    entry = {"src": [w, h], "dst": list(target), "snapped": list(snapped),
             "src_sha256": sha256_bytes(src.tobytes()), "sha256": sha256_bytes(arr.tobytes())}
    if arr.size <= 64 * 1024:
      fname = f"{w}x{h}_to_{target[0]}x{target[1]}.npy"
      write_npy(os.path.join(rdir, fname), arr)
      entry["file"] = "resize/" + fname
    cases.append(entry)
  snaps = []
  for w, h in [(1024, 1024), (1000, 700), (31, 31), (32, 32), (33, 65), (4096, 4096),
               (4097, 4096), (5000, 4000), (8192, 8192), (10000, 100), (100, 10000),
               (6000, 3000), (2048, 1365), (1, 1), (4500, 4000), (16384, 1024)]:
    snaps.append({"size": [w, h], "snapped": list(pipeline_mod._snap_reference_size(cfg, (w, h)))})
  fixture = {
    "format": "ideogram46-host-fixture/1",
    "gate": "resize",
    "source": "PIL.Image.resize(size, Image.Resampling.BICUBIC), Pillow " + PIL.__version__ +
              "; ideogram-oss/ideogram4.6@8d4685de _snap_reference_size",
    "cases": cases,
    "snap": snaps,
  }
  with open(os.path.join(out_dir, "resize_bicubic.json"), "w") as f:
    json.dump(fixture, f, indent=1)
  return {"cases": len(cases), "snaps": len(snaps)}


# ------------------------------------------------------------------- main


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--official", required=True)
  ap.add_argument("--model", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--full", default=None)
  ap.add_argument("--only", default="g1,g2,g3,g4,resize")
  args = ap.parse_args()
  os.makedirs(args.out, exist_ok=True)
  import torch

  torch.set_num_threads(4)
  pipeline_mod, modeling_mod, scheduler_mod, presets_mod = import_official(args.official)
  only = set(args.only.split(","))
  report = {"python": sys.version.split()[0], "torch": torch.__version__,
            "numpy": np.__version__}
  if "g2" in only:
    report["g2"] = gen_g2(scheduler_mod, presets_mod, args.out)
  if "g3" in only:
    report["g3"] = gen_g3(pipeline_mod, modeling_mod, args.out, args.full)
  if "g4" in only:
    report["g4"] = gen_g4(args.out)
  if "resize" in only:
    report["resize"] = gen_resize(pipeline_mod, args.out)
  if "g1" in only:
    report["g1"] = gen_g1(pipeline_mod, args.model, args.out)
  print(json.dumps(report, indent=1))
  return 0


if __name__ == "__main__":
  sys.exit(main())
