# -*- coding: utf-8 -*-
"""
s4batch.py -- batched inference engine for S4PRED.

Drop this file inside your cloned `s4pred/` directory (next to network.py,
utilities.py, run_model.py). It imports the upstream model unmodified.

Why this exists
---------------
Upstream `run_model.py` loops one sequence at a time. The network is a
bidirectional GRU stack, which is *sequential in the length dimension*: the
only axis you can parallelise over is the batch. One-at-a-time inference
therefore leaves a GPU almost completely idle.

The only correctness hazard when batching a bi-directional RNN is padding.
The reverse-direction pass, if handed a right-padded tensor, begins its
hidden state on pad tokens and silently corrupts the N-terminal region of
every sequence shorter than the batch maximum. This module fixes that
*without touching upstream code* by registering forward hooks on every
nn.RNNBase module in the graph:

    pre-hook  : pack_padded_sequence(x, lengths, enforce_sorted=False)
    post-hook : pad_packed_sequence(out, total_length=L_max)

Embedding / Linear / activation layers are position-wise, so garbage at pad
positions there is harmless -- it never leaks into a real position, and we
slice it off at the end. The recurrent layers are the only ones that mix
across positions, and those are exactly the ones the hooks cover.

Tokenisation is *derived at runtime* from upstream's own `loadfasta`, by
round-tripping a probe sequence containing all 20 canonical residues. That
way we can never silently disagree with the vocabulary the weights were
trained on, regardless of how utilities.py names things internally.
"""

from __future__ import annotations

import os
import tempfile
import threading

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pad_packed_sequence

# ---------------------------------------------------------------------------
# Class order.
#
# PSIPRED .ss2 columns are  Coil, Helix, Strand  -- index 0/1/2.
# Verify this for your checkout with:   python run_model_batched.py --validate
# If the validator reports a mismatch, permute this string rather than
# touching anything else in the file.
# ---------------------------------------------------------------------------
CLASS_ORDER = "CHE"
_SS_LUT = np.frombuffer(CLASS_ORDER.encode("ascii"), dtype=np.uint8)

# Residues outside the canonical 20 are folded onto the unknown token.
# B/Z/J are ambiguity codes, U/O are the 21st/22nd residues, * is a stop
# that survives some RefSeq translations.
_NONCANONICAL = "BZJUO*-."

_state = threading.local()


# ---------------------------------------------------------------------------
# Tokeniser calibration
# ---------------------------------------------------------------------------
def _find_token_vector(obj, want_len, _depth=0):
    """Recursively hunt a nested structure for an integer vector of length N."""
    if _depth > 6:
        return None
    if isinstance(obj, torch.Tensor):
        arr = obj.detach().cpu().numpy()
    elif isinstance(obj, np.ndarray):
        arr = obj
    else:
        arr = None

    if arr is not None:
        arr = np.squeeze(arr)
        if arr.ndim == 1 and arr.shape[0] == want_len and np.issubdtype(arr.dtype, np.integer):
            return arr.astype(np.int64)
        return None

    if isinstance(obj, (list, tuple)):
        if len(obj) == want_len and all(isinstance(v, int) for v in obj):
            return np.asarray(obj, dtype=np.int64)
        for item in obj:
            hit = _find_token_vector(item, want_len, _depth + 1)
            if hit is not None:
                return hit
    if isinstance(obj, dict):
        for item in obj.values():
            hit = _find_token_vector(item, want_len, _depth + 1)
            if hit is not None:
                return hit
    return None


def calibrate_tokenizer(verbose=True):
    """Derive the amino-acid -> token id map from upstream's own loadfasta().

    Returns (lut, unk_id) where lut is a 256-entry uint8-indexable int64 array
    mapping ASCII codepoint -> token id, so tokenising is a single fancy-index.
    """
    from utilities import loadfasta  # upstream module

    probe = "ACDEFGHIKLMNPQRSTVWYX"
    fh = tempfile.NamedTemporaryFile("w", suffix=".fasta", delete=False)
    try:
        fh.write(">probe\n" + probe + "\n")
        fh.close()
        loaded = loadfasta(fh.name)
    finally:
        os.unlink(fh.name)

    toks = _find_token_vector(loaded, len(probe))
    if toks is None:
        raise RuntimeError(
            "Could not recover the token vector from loadfasta() output. "
            "Open utilities.py, find the amino-acid->int dict, and hard-code "
            "it here instead."
        )

    mapping = {aa: int(t) for aa, t in zip(probe, toks)}
    unk_id = mapping["X"]

    lut = np.full(256, unk_id, dtype=np.int64)
    for aa, tid in mapping.items():
        lut[ord(aa)] = tid
        lut[ord(aa.lower())] = tid
    for aa in _NONCANONICAL:
        lut[ord(aa)] = unk_id

    if verbose:
        print(f"[s4batch] tokeniser calibrated: {mapping}")
        print(f"[s4batch] unknown/pad token id = {unk_id}")
    return lut, unk_id


def tokenize(seq: str, lut: np.ndarray) -> np.ndarray:
    return lut[np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)]


# ---------------------------------------------------------------------------
# RNN packing hooks
# ---------------------------------------------------------------------------
def _rnn_pre_hook(module, inputs):
    lengths = getattr(_state, "lengths", None)
    if lengths is None or not inputs:
        return None
    x = inputs[0]
    if isinstance(x, PackedSequence):
        return None
    packed = pack_padded_sequence(
        x, lengths, batch_first=module.batch_first, enforce_sorted=False
    )
    return (packed,) + tuple(inputs[1:])


def _rnn_post_hook(module, inputs, output):
    lengths = getattr(_state, "lengths", None)
    if lengths is None:
        return None
    if isinstance(output, tuple):
        out, rest = output[0], output[1:]
    else:
        out, rest = output, None
    if not isinstance(out, PackedSequence):
        return None
    padded, _ = pad_packed_sequence(
        out,
        batch_first=module.batch_first,
        total_length=getattr(_state, "total_length", None),
    )
    return (padded,) + rest if rest is not None else padded


def _install_hooks(root: nn.Module) -> int:
    n = 0
    for mod in root.modules():
        if isinstance(mod, nn.RNNBase):
            mod.register_forward_pre_hook(_rnn_pre_hook)
            mod.register_forward_hook(_rnn_post_hook)
            n += 1
    return n


# ---------------------------------------------------------------------------
# Submodel discovery
# ---------------------------------------------------------------------------
def _discover_submodels(root: nn.Module):
    """Find the individual ensemble members inside the S4PRED wrapper.

    We call the members directly rather than S4PRED.forward() because the
    upstream forward collapses the batch dimension (its ONNX signature maps
    tokens (1, L) -> log_probs (L, 3)).
    """
    found = []
    for child in root.children():
        if isinstance(child, (nn.ModuleList, nn.Sequential)) and not any(
            isinstance(m, nn.RNNBase) for m in child.children()
        ):
            found.extend(
                c for c in child.children()
                if any(isinstance(m, nn.RNNBase) for m in c.modules())
            )
        elif any(isinstance(m, nn.RNNBase) for m in child.modules()):
            found.append(child)
    return found or [root]


# ---------------------------------------------------------------------------
# Weight loading
#
# Upstream network.S4PRED() builds five GRUnet members with RANDOM weights.
# The trained weights are only loaded inside run_model.py, so anything that
# constructs S4PRED() directly must load them itself. Without this step the
# model predicts noise (almost no helix, mostly coil/strand).
# ---------------------------------------------------------------------------
def _load_weights(net: nn.Module, verbose=True):
    wdir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "weights")
    members = [getattr(net, f"model_{i}", None) for i in range(1, 6)]
    if any(m is None for m in members):
        raise RuntimeError("Expected S4PRED to have attributes model_1..model_5.")
    for i, m in enumerate(members, start=1):
        path = os.path.join(wdir, f"weights_{i}.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Download and extract weights.tar.gz into "
                f"{wdir} (see the S4PRED README).")
        before = next(m.parameters()).detach().clone()
        state = torch.load(path, map_location="cpu")
        m.load_state_dict(state, strict=True)
        if torch.equal(before, next(m.parameters()).detach()):
            raise RuntimeError(f"Loading {path} did not change model_{i}'s weights.")
    if verbose:
        print(f"[s4batch] trained weights loaded   : {wdir}/weights_1..5.pt")


class BatchedS4PRED:
    """Batched, length-bucketed, padding-safe S4PRED ensemble."""

    def __init__(self, device="cuda", fp16=True, members=None, verbose=True):
        from network import S4PRED  # upstream module

        self.device = torch.device(device)
        self.fp16 = bool(fp16) and self.device.type == "cuda"

        net = S4PRED()
        _load_weights(net, verbose=verbose)
        net.eval()
        net.requires_grad_(False)

        self.models = _discover_submodels(net)
        if members is not None:
            self.models = self.models[:members]
        self._root = net.to(self.device)

        n_hooks = _install_hooks(net)
        self.lut, self.unk_id = calibrate_tokenizer(verbose=verbose)

        if verbose:
            print(f"[s4batch] ensemble members in use : {len(self.models)}")
            print(f"[s4batch] recurrent layers hooked : {n_hooks}")
            print(f"[s4batch] device / dtype          : {self.device} / "
                  f"{'fp16' if self.fp16 else 'fp32'}")
        if n_hooks == 0:
            raise RuntimeError(
                "No nn.RNNBase modules found -- packing hooks did not install. "
                "Batching would be numerically wrong. Aborting."
            )

    # -- internals ---------------------------------------------------------
    def _logits(self, model, tokens):
        out = model(tokens)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if out.dim() == 2:  # some members squeeze when B == 1
            out = out.unsqueeze(0)
        if out.shape[0] != tokens.shape[0] or out.shape[1] != tokens.shape[1]:
            raise RuntimeError(
                f"Unexpected member output shape {tuple(out.shape)} for input "
                f"{tuple(tokens.shape)}; expected (B, L, 3)."
            )
        return out

    @torch.inference_mode()
    def _probs(self, seqs):
        """Core forward. Returns (probs (B, L_max, 3) float32 on device, lengths)."""
        lengths = [len(s) for s in seqs]
        max_len = max(lengths)
        batch = np.full((len(seqs), max_len), self.unk_id, dtype=np.int64)
        for i, s in enumerate(seqs):
            batch[i, : lengths[i]] = tokenize(s, self.lut)

        tokens = torch.from_numpy(batch).to(self.device, non_blocking=True)
        _state.lengths = torch.tensor(lengths, dtype=torch.int64)  # must be CPU
        _state.total_length = max_len
        try:
            acc = None
            amp = torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16)
            with amp:
                for model in self.models:
                    p = torch.softmax(self._logits(model, tokens).float(), dim=-1)
                    acc = p if acc is None else acc + p
            probs = acc / len(self.models)
        finally:
            _state.lengths = None
            _state.total_length = None

        return probs, lengths

    def predict_batch(self, seqs):
        """seqs: list[str]. Returns (states, confs), lists of per-seq uint8 arrays.

        states: class index per residue, index into CLASS_ORDER.
        confs : round(max_class_prob * 255) per residue.
        """
        probs, lengths = self._probs(seqs)
        conf, state = probs.max(dim=-1)
        state_np = state.to(torch.uint8).cpu().numpy()
        conf_np = (conf.clamp_(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
        return (
            [state_np[i, : lengths[i]] for i in range(len(seqs))],
            [conf_np[i, : lengths[i]] for i in range(len(seqs))],
        )

    def predict_batch_probs(self, seqs):
        """As predict_batch, plus per-seq (L, 3) uint8 arrays of all three
        class probabilities scaled to 0-255, column order == CLASS_ORDER."""
        probs, lengths = self._probs(seqs)
        conf, state = probs.max(dim=-1)
        state_np = state.to(torch.uint8).cpu().numpy()
        conf_np = (conf.clamp_(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
        prob_np = (probs.clamp_(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
        return (
            [state_np[i, : lengths[i]] for i in range(len(seqs))],
            [conf_np[i, : lengths[i]] for i in range(len(seqs))],
            [np.ascontiguousarray(prob_np[i, : lengths[i], :]) for i in range(len(seqs))],
        )

    @staticmethod
    def to_string(states: np.ndarray) -> str:
        return _SS_LUT[states].tobytes().decode("ascii")


# ---------------------------------------------------------------------------
# Length bucketing
# ---------------------------------------------------------------------------
def bucket_batches(items, max_tokens=200_000, max_batch=1024, solo_above=4096):
    """Yield lists of (key, seq) grouped so B * L_max stays under max_tokens.

    `items` is sorted by length first, so each batch contains near-equal
    lengths and padding waste stays near zero. Sequences longer than
    `solo_above` are emitted alone to stop one titin from blowing up the
    activation footprint of an otherwise ordinary batch.
    """
    items = sorted(items, key=lambda kv: len(kv[1]))
    batch, cur_max = [], 0
    for key, seq in items:
        L = len(seq)
        if L > solo_above:
            if batch:
                yield batch
                batch, cur_max = [], 0
            yield [(key, seq)]
            continue
        new_max = max(cur_max, L)
        if batch and (new_max * (len(batch) + 1) > max_tokens or len(batch) >= max_batch):
            yield batch
            batch, cur_max = [(key, seq)], L
        else:
            batch.append((key, seq))
            cur_max = new_max
    if batch:
        yield batch
