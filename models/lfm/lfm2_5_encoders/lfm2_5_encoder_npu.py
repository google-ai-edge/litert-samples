# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Static-shape exportable modules for the LFM2.5 bidirectional encoders.

Two graphs per checkpoint, 128 tokens each:

  * the token embedder, `token_ids` int32 [1, 128] -> `embeddings` [1, 128, H];
  * the core: the 16 (230M: 14) bidirectional LFM2 layers and the task head,
    float32 inputs and outputs only, in forms the NPU compilers take and that
    16-bit floats keep in range:
    - each RMSNorm as the text recipe's `PlainRMSNorm` (x over max|x|);
    - the centered 3-tap short convolution as three shifted products, with the
      rows of `conv_mask` = 0 zeroed before `in_proj`;
    - attention in query blocks through `bmm_4d`, `rotate_half` as a matmul,
      and padded keys at -30,000 (finite in 16-bit floats);
    - powers of two moved between weights and the norm or projection in front
      of them, which leaves the float32 result the same.

`Reference*` classes are the float32 PyTorch reference: the checkpoints'
bidirectional LFM2 written on transformers' `Lfm2Model`, and each task head as
the checkpoint's own modeling file computes it.
"""

import json
import math
from pathlib import Path

from litert_torch.generative.custom_ops import bmm_4d as bmm_lib
from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers.models.lfm2 import configuration_lfm2
from transformers.models.lfm2 import modeling_lfm2

import lfm2_5_npu_extension as text_ext

SEQ_LEN = 128
MAX_RULES = 8  # rule or route slots of the policy linter and the router
COLBERT_QUERY_LEN = 32  # config_sentence_transformers.json: query_length
# Padded keys: -1e9 is -inf in 16-bit floats.
MASK_FLOOR = -30000.0
# Powers of two that keep the int8 fully connected sums under 65,504 in 16-bit
# floats; each is undone by the layer after it.
FFN_SCALE = 4.0  # ffn_norm / 4, w1 * 4
W2_SCALE = 16.0  # w3 / 16, w2 * 16
CONV_OUT_SCALE = 8.0  # the C rows of in_proj / 8, out_proj * 8
ATTN_OUT_SCALE = 4.0  # v_proj / 4, out_proj * 4
TASKS = ("embedding", "colbert", "mlm", "diffusion", "pii", "policy_linter",
         "prompt_router", "spellchecker")


def _scaled(linear, factor):
  return text_ext._scaled_linear(linear, factor)  # pylint: disable=protected-access


def _plain_norm(norm, divisor):
  """`norm` as the text recipe's PlainRMSNorm, with its weight over `divisor`."""
  weight = nn.Parameter(norm.weight.detach() / divisor, requires_grad=False)
  return text_ext.PlainRMSNorm(weight, norm.variance_epsilon)


class PlainL2Norm(nn.Module):
  """`F.normalize(x, dim=-1)` on x over max|x|, so the squares stay in range."""

  def forward(self, x):
    m = x.abs().amax(-1, keepdim=True) + 1e-4
    y = x / m
    eps_term = (1e-6 / m) * (1e-6 / m)  # F.normalize's eps of 1e-12 over m^2
    return y * torch.rsqrt((y * y).sum(-1, keepdim=True) + eps_term)


class NpuShortConv(nn.Module):
  """The checkpoints' centered (padding 1) gated short convolution."""

  def __init__(self, conv):
    super().__init__()
    if conv.in_proj.bias is not None:
      raise ValueError("conv_bias=True: a zeroed row would not stay zero")
    h = conv.in_proj.out_features // 3
    self.in_proj = _scaled(conv.in_proj, 1.0)
    with torch.no_grad():
      self.in_proj.weight[h:2 * h] /= CONV_OUT_SCALE
    self.out_proj = _scaled(conv.out_proj, CONV_OUT_SCALE)
    # The depthwise weight [H, 1, K] as channels-last taps [1, 1, H].
    taps = conv.conv.weight.detach().squeeze(1).transpose(0, 1).unsqueeze(0)
    self.kernel = taps.shape[1]
    for k in range(self.kernel):
      self.register_buffer(f"tap_{k}", taps[:, k:k + 1].contiguous(),
                           persistent=False)
    self.register_buffer("zero_pad", torch.zeros(1, self.kernel // 2, h),
                         persistent=False)
    self.bias = conv.conv.bias

  def forward(self, x, conv_mask):
    b, c, x_proj = self.in_proj(x * conv_mask).chunk(3, dim=-1)
    padded = torch.cat([self.zero_pad, b * x_proj, self.zero_pad], dim=1)
    out = padded[:, :SEQ_LEN] * self.tap_0
    for k in range(1, self.kernel):
      out = out + padded[:, k:k + SEQ_LEN] * getattr(self, f"tap_{k}")
    if self.bias is not None:
      out = out + self.bias
    return self.out_proj(c * out)


class NpuAttention(nn.Module):
  """Bidirectional grouped-query attention in the text recipe's query blocks."""

  def __init__(self, attn):
    super().__init__()
    self.head_dim = attn.head_dim
    self.heads = attn.q_proj.out_features // self.head_dim
    self.kv_heads = attn.k_proj.out_features // self.head_dim
    self.scaling = attn.scaling
    self.q_proj = _scaled(attn.q_proj, 1.0)
    self.k_proj = _scaled(attn.k_proj, 1.0)
    self.v_proj = _scaled(attn.v_proj, 1.0 / ATTN_OUT_SCALE)
    self.out_proj = _scaled(attn.out_proj, ATTN_OUT_SCALE)
    self.q_layernorm = _plain_norm(attn.q_layernorm, 1.0)
    self.k_layernorm = _plain_norm(attn.k_layernorm, 1.0)

  def forward(self, x, cos, sin, key_bias):
    t, hd, kvh = SEQ_LEN, self.head_dim, self.kv_heads
    groups = self.heads // kvh
    rotate = text_ext.rotate_half_by_matmul
    k = self.k_layernorm(self.k_proj(x).reshape(1, t, kvh, hd))
    k = k.permute(0, 2, 1, 3)
    k = k * cos + rotate(k) * sin
    # bmm_4d contracts the last axis: the values as [1, kvh, hd, t].
    v = self.v_proj(x).reshape(1, t, kvh, hd).permute(0, 2, 3, 1)
    outputs = []
    block = text_ext._QUERY_BLOCK  # pylint: disable=protected-access
    for i in range(0, t, block):
      rows = slice(i, min(i + block, t))
      b = rows.stop - rows.start
      q = self.q_layernorm(self.q_proj(x[:, rows]).reshape(1, b, self.heads, hd))
      q = q.permute(0, 2, 1, 3)
      q = q * cos[:, :, rows] + rotate(q) * sin[:, :, rows]
      q = q.reshape(1, kvh, groups * b, hd) * self.scaling
      probs = torch.softmax(bmm_lib.bmm_4d(q, k) + key_bias, dim=-1)
      out = bmm_lib.bmm_4d(probs, v).reshape(1, self.heads, b, hd)
      outputs.append(out.permute(0, 2, 1, 3))
    return self.out_proj(torch.cat(outputs, dim=1).reshape(1, t, -1))


class NpuLayer(nn.Module):

  def __init__(self, layer, is_attention):
    super().__init__()
    self.is_attention = is_attention
    self.operator_norm = _plain_norm(layer.operator_norm, 1.0)
    self.op = NpuAttention(layer.self_attn) if is_attention else NpuShortConv(
        layer.conv)
    self.ffn_norm = _plain_norm(layer.ffn_norm, FFN_SCALE)
    ff = layer.feed_forward
    self.w1 = _scaled(ff.w1, FFN_SCALE)
    self.w3 = _scaled(ff.w3, FFN_SCALE / W2_SCALE)
    self.w2 = _scaled(ff.w2, W2_SCALE)

  def forward(self, h, cos, sin, key_bias, conv_mask):
    x = self.operator_norm(h)
    h = h + (self.op(x, cos, sin, key_bias) if self.is_attention
             else self.op(x, conv_mask))
    x = self.ffn_norm(h)
    return h + self.w2(F.silu(self.w1(x)) * self.w3(x))


class NpuBackbone(nn.Module):
  """The layers and final norm; the output is the hidden state over head_scale."""

  def __init__(self, lfm2, head_scale):
    super().__init__()
    cfg = lfm2.config
    self.hidden_size = cfg.hidden_size
    with torch.no_grad():
      cos, sin = lfm2.rotary_emb(torch.zeros(1, SEQ_LEN, cfg.hidden_size),
                                 position_ids=torch.arange(SEQ_LEN)[None])
    self.register_buffer("cos", cos.unsqueeze(1), persistent=False)
    self.register_buffer("sin", sin.unsqueeze(1), persistent=False)
    self.layers = nn.ModuleList(
        NpuLayer(layer, kind == "full_attention")
        for layer, kind in zip(lfm2.layers, cfg.layer_types))
    self.norm = _plain_norm(lfm2.embedding_norm, head_scale)

  def forward(self, embeddings, attention_mask, conv_mask):
    key_bias = (1.0 - attention_mask).reshape(1, 1, 1, SEQ_LEN) * MASK_FLOOR
    conv_mask = conv_mask.reshape(1, SEQ_LEN, 1)
    h = embeddings
    for layer in self.layers:
      h = layer(h, self.cos, self.sin, key_bias, conv_mask)
    return self.norm(h)


class TokenEmbedder(nn.Module):

  def __init__(self, embed_tokens):
    super().__init__()
    self.table = nn.Embedding.from_pretrained(embed_tokens.weight.detach())

  def forward(self, token_ids):
    return {"embeddings": self.table(token_ids)}


class EmbeddingCore(nn.Module):
  """LFM2.5-Embedding-350M: the first token, L2-normalized."""

  def __init__(self, backbone):
    super().__init__()
    self.backbone, self.l2 = backbone, PlainL2Norm()

  def forward(self, embeddings, attention_mask):
    h = self.backbone(embeddings, attention_mask, attention_mask)
    return {"embedding": self.l2(h[:, 0])}


class ColBertCore(nn.Module):
  """LFM2.5-ColBERT-350M: per-token 128-d vectors, L2-normalized.

  `conv_mask` is 1 on the query's expansion tokens too: they are not attended
  to (`attention_mask` 0) but the convolution reads them, as in the checkpoint.
  """

  def __init__(self, backbone, dense, head_scale):
    super().__init__()
    self.backbone, self.l2 = backbone, PlainL2Norm()
    self.dense = _scaled(dense, head_scale)

  def forward(self, embeddings, attention_mask, conv_mask):
    h = self.backbone(embeddings, attention_mask, conv_mask)
    return {"token_embeddings": self.l2(self.dense(h))}


class TokenLogitsCore(nn.Module):
  """Masked LM, masked diffusion LM and PII tagger: one linear layer per token."""

  def __init__(self, backbone, head, head_scale):
    super().__init__()
    self.backbone, self.head = backbone, _scaled(head, head_scale)

  def forward(self, embeddings, attention_mask):
    return {"logits": self.head(
        self.backbone(embeddings, attention_mask, attention_mask))}


class RuleMatchingCore(nn.Module):
  """LFM2.5-Encoder-350M-Policy-Linter: a score per text token and rule.

  `rule_pool` [1, 8, 128] holds each rule's token weights (rows of unused
  rules are zero); `scores` [1, 128, 8], a rule matches where sigmoid > 0.5.
  """

  def __init__(self, backbone, tok_proj, rule_proj, score_bias, head_scale):
    super().__init__()
    self.backbone = backbone
    self.tok_proj = _scaled(tok_proj, head_scale)
    self.inv_sqrt_d = 1.0 / math.sqrt(tok_proj.out_features)
    self.rule_proj = _scaled(rule_proj, head_scale)
    self.register_buffer("score_bias", score_bias.detach().reshape(1, 1, 1),
                         persistent=False)

  def forward(self, embeddings, attention_mask, rule_pool):
    h = self.backbone(embeddings, attention_mask, attention_mask)
    d = self.backbone.hidden_size
    rules = bmm_lib.bmm_4d(rule_pool.reshape(1, 1, MAX_RULES, SEQ_LEN),
                           h.permute(0, 2, 1).reshape(1, 1, d, SEQ_LEN))
    rp = self.rule_proj(rules.reshape(1, MAX_RULES, d))
    tp = self.tok_proj(h) * self.inv_sqrt_d
    scores = bmm_lib.bmm_4d(tp.reshape(1, 1, SEQ_LEN, -1),
                            rp.reshape(1, 1, MAX_RULES, -1))
    return {"scores": scores.reshape(1, SEQ_LEN, MAX_RULES) + self.score_bias}


class RoutingCore(nn.Module):
  """LFM2.5-Encoder-350M-Prompt-Router: a logit per route.

  `text_pool` [1, 1, 128] and `category_pool` [1, 8, 128] hold the token
  weights of the text and of each route; logits of unused routes are only the
  bias, so take the softmax over the routes in use.
  """

  def __init__(self, backbone, tok_proj, rule_proj, logit_scale, score_bias,
               head_scale):
    super().__init__()
    self.backbone, self.l2 = backbone, PlainL2Norm()
    self.tok_proj = _scaled(tok_proj, head_scale)
    self.rule_proj = _scaled(rule_proj, head_scale)
    self.logit_scale = float(torch.clamp(logit_scale.exp(), max=30.0))
    self.register_buffer("score_bias", score_bias.detach().reshape(1, 1),
                         persistent=False)

  def forward(self, embeddings, attention_mask, text_pool, category_pool):
    h = self.backbone(embeddings, attention_mask, attention_mask)
    d = self.backbone.hidden_size
    h_t = h.permute(0, 2, 1).reshape(1, 1, d, SEQ_LEN)
    text = bmm_lib.bmm_4d(text_pool.reshape(1, 1, 1, SEQ_LEN), h_t)
    cats = bmm_lib.bmm_4d(category_pool.reshape(1, 1, MAX_RULES, SEQ_LEN), h_t)
    q = self.l2(self.tok_proj(text.reshape(1, d))) * self.logit_scale
    c = self.l2(self.rule_proj(cats.reshape(1, MAX_RULES, d)))
    logits = bmm_lib.bmm_4d(q.reshape(1, 1, 1, -1), c.reshape(1, 1, MAX_RULES, -1))
    return {"logits": logits.reshape(1, MAX_RULES) + self.score_bias}


class SpellcheckerCore(nn.Module):
  """LFM2.5-Encoder-350M-Spellchecker: GECToR edit tags per token.

  The checkpoint's label logits are [base, replace, append], with replace and
  append each `proj(h) @ E.T + bias` over the first V rows E of the input
  embedding (V = 64,400). Here each product is one fused linear layer, and the
  three parts are separate outputs, so no axis passes 65,536.
  """

  def __init__(self, backbone, ref, head_scale):
    super().__init__()
    self.backbone = backbone
    self.detect_head = _scaled(ref.detect_head, head_scale)
    self.base_head = _scaled(ref.base_head, head_scale)
    e = ref.backbone.lfm2.embed_tokens.weight.detach()[:ref.vocab_size]

    def fused(proj, bias):
      out = nn.Linear(proj.in_features, e.shape[0])
      out.weight = nn.Parameter(e @ proj.weight.detach() * head_scale,
                                requires_grad=False)
      out.bias = nn.Parameter(e @ proj.bias.detach() + bias.detach(),
                              requires_grad=False)
      return out

    self.replace_head = fused(ref.replace_proj, ref.replace_bias)
    self.append_head = fused(ref.append_proj, ref.append_bias)

  def forward(self, embeddings, attention_mask):
    h = self.backbone(embeddings, attention_mask, attention_mask)
    return {"detect_logits": self.detect_head(h),
            "base_logits": self.base_head(h),
            "replace_logits": self.replace_head(h),
            "append_logits": self.append_head(h)}


def build_npu_exportables(ref, head_scale):
  """(token embedder, core) of a `ReferenceEncoder`."""
  lfm2 = ref.backbone.lfm2
  backbone = NpuBackbone(lfm2, head_scale)
  task = ref.task
  if task == "embedding":
    core = EmbeddingCore(backbone)
  elif task == "colbert":
    core = ColBertCore(backbone, ref.dense, head_scale)
  elif task in ("mlm", "diffusion"):
    core = TokenLogitsCore(backbone, ref.lm_head, head_scale)
  elif task == "pii":
    core = TokenLogitsCore(backbone, ref.classifier, head_scale)
  elif task == "policy_linter":
    core = RuleMatchingCore(backbone, ref.tok_proj, ref.rule_proj,
                            ref.score_bias, head_scale)
  elif task == "prompt_router":
    core = RoutingCore(backbone, ref.tok_proj, ref.rule_proj, ref.logit_scale,
                       ref.score_bias, head_scale)
  else:
    core = SpellcheckerCore(backbone, ref, head_scale)
  return TokenEmbedder(lfm2.embed_tokens).eval(), core.eval()


def sample_inputs(task, hidden_size):
  """The core's inputs for the export, by name."""
  out = {"embeddings": torch.zeros(1, SEQ_LEN, hidden_size),
         "attention_mask": torch.ones(1, SEQ_LEN)}
  if task == "colbert":
    out["conv_mask"] = torch.ones(1, SEQ_LEN)
  elif task == "policy_linter":
    out["rule_pool"] = torch.zeros(1, MAX_RULES, SEQ_LEN)
  elif task == "prompt_router":
    out["text_pool"] = torch.zeros(1, 1, SEQ_LEN)
    out["category_pool"] = torch.zeros(1, MAX_RULES, SEQ_LEN)
  return out


def _centered_shortconv_forward(self, hidden_states, past_key_values=None,
                                cache_position=None, attention_mask=None,
                                **kwargs):
  """The checkpoints' `_noncausal_shortconv_forward`: zero masked rows, pad 1."""
  del past_key_values, cache_position, kwargs
  if attention_mask is not None:
    hidden_states = hidden_states * attention_mask[:, :, None]
  b, c, x = self.in_proj(hidden_states).transpose(-1, -2).chunk(3, dim=-2)
  k = self.conv.weight.shape[-1]
  out = F.conv1d(b * x, self.conv.weight, self.conv.bias, padding=k // 2,
                 groups=x.shape[1])
  return self.out_proj((c * out).transpose(-1, -2))


class ReferenceBidirectionalLfm2Model(nn.Module):
  """Float32 bidirectional LFM2: no causal mask, centered convolutions."""

  def __init__(self, config):
    super().__init__()
    config = configuration_lfm2.Lfm2Config.from_dict(
        {**config.to_dict(), "use_cache": False, "_attn_implementation": "eager"})
    self.config = config
    self.lfm2 = modeling_lfm2.Lfm2Model(config).float()
    for m in self.lfm2.modules():
      if isinstance(m, modeling_lfm2.Lfm2Attention):
        m.is_causal = False
      elif isinstance(m, modeling_lfm2.Lfm2ShortConv):
        m.forward = _centered_shortconv_forward.__get__(m)

  def forward(self, input_ids, attention_mask, conv_mask=None):
    h = self.lfm2.embed_tokens(input_ids)
    pos = torch.arange(h.shape[1])[None]
    rope = self.lfm2.rotary_emb(h, position_ids=pos)
    key_bias = ((attention_mask == 0).float() * -1e9)[:, None, None, :]
    conv_mask = attention_mask if conv_mask is None else conv_mask
    for layer, kind in zip(self.lfm2.layers, self.config.layer_types):
      h = layer(h, attention_mask=key_bias if kind == "full_attention"
                else conv_mask.float(), position_embeddings=rope,
                position_ids=pos, past_key_values=None)
    return self.lfm2.embedding_norm(h)


def _linear(weights, name, bias=True):
  w = weights[f"{name}.weight"]
  out = nn.Linear(w.shape[1], w.shape[0], bias=bias)
  out.weight = nn.Parameter(w, requires_grad=False)
  if bias:
    out.bias = nn.Parameter(weights[f"{name}.bias"], requires_grad=False)
  return out


class ReferenceEncoder(nn.Module):
  """A checkpoint of `task` from its local folder, in float32."""

  def __init__(self, task, model_dir: Path):
    super().__init__()
    self.task = task
    cfg = json.loads((model_dir / "config.json").read_text())
    weights = {k: v.float() for k, v in
               load_file(model_dir / "model.safetensors").items()}
    if task == "spellchecker":
      # The tagger's config names its encoder; build_lfm2_5_encoders.py's
      # download stage puts that encoder's config.json in encoder/.
      lfm_cfg = json.loads((model_dir / "encoder" / "config.json").read_text())
      prefix = "encoder."
    else:
      lfm_cfg = cfg
      prefix = "lfm2." if any(k.startswith("lfm2.") for k in weights) else ""
    self.backbone = ReferenceBidirectionalLfm2Model(
        configuration_lfm2.Lfm2Config.from_dict(lfm_cfg))
    trunk = {k[len(prefix):]: v for k, v in weights.items()
             if k.startswith(prefix) and k[len(prefix):].split(".")[0]
             in ("embed_tokens", "layers", "embedding_norm")}
    self.backbone.lfm2.load_state_dict(trunk, strict=True)

    if task == "colbert":
      dense = load_file(model_dir / "1_Dense" / "model.safetensors")
      self.dense = _linear({k: v.float() for k, v in dense.items()}, "linear",
                           bias=False)
    elif task in ("mlm", "diffusion"):
      self.lm_head = _linear(
          weights if "lm_head.weight" in weights else
          {"lm_head.weight": self.backbone.lfm2.embed_tokens.weight.detach()},
          "lm_head", bias=False)
    elif task == "pii":
      self.classifier = _linear(weights, "classifier")
    elif task in ("policy_linter", "prompt_router"):
      self.tok_proj = _linear(weights, "tok_proj")
      self.rule_proj = _linear(weights, "rule_proj")
      self.score_bias = weights["score_bias"]
      if task == "prompt_router":
        self.logit_scale = weights["logit_scale"]
    elif task == "spellchecker":
      if not cfg.get("tie_replace") or cfg.get("multi_head") or cfg.get("use_swap"):
        raise ValueError("only tie_replace=True, multi_head=False,"
                         " use_swap=False taggers are supported")
      self.vocab_size = (cfg["num_tags"] - 2) // 2
      for name in ("detect_head", "base_head", "replace_proj", "append_proj"):
        setattr(self, name, _linear(weights, name))
      self.replace_bias = weights["replace_bias"]
      self.append_bias = weights["append_bias"]
    elif task != "embedding":
      raise ValueError(f"unknown task {task}")
    self.eval()

  def forward(self, input_ids, attention_mask, conv_mask=None, rule_pool=None,
              text_pool=None, category_pool=None):
    """The task's outputs, named as the core's."""
    h = self.backbone(input_ids, attention_mask, conv_mask)
    t = self.task
    if t == "embedding":
      return {"embedding": F.normalize(h[:, 0], dim=-1)}
    if t == "colbert":
      return {"token_embeddings": F.normalize(self.dense(h), dim=-1)}
    if t in ("mlm", "diffusion"):
      return {"logits": self.lm_head(h)}
    if t == "pii":
      return {"logits": self.classifier(h)}
    if t == "policy_linter":
      tp, rp = self.tok_proj(h), self.rule_proj(torch.bmm(rule_pool, h))
      scores = torch.einsum("btd,brd->btr", tp, rp) / math.sqrt(tp.shape[-1])
      return {"scores": scores + self.score_bias}
    if t == "prompt_router":
      q = F.normalize(self.tok_proj(torch.bmm(text_pool, h).squeeze(1)), dim=-1)
      c = F.normalize(self.rule_proj(torch.bmm(category_pool, h)), dim=-1)
      scale = torch.clamp(self.logit_scale.exp(), max=30.0)
      return {"logits": torch.einsum("bd,brd->br", q, c) * scale + self.score_bias}
    e = self.backbone.lfm2.embed_tokens.weight[:self.vocab_size]
    return {"detect_logits": self.detect_head(h),
            "base_logits": self.base_head(h),
            "replace_logits": self.replace_proj(h) @ e.t() + self.replace_bias,
            "append_logits": self.append_proj(h) @ e.t() + self.append_bias}
