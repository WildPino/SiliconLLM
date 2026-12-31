#!/usr/bin/env python3
# Sparse Capacity, phase 6 (docs/research/SPARSE_CAPACITY/F6_PROTOCOL.md sections 5-6; F6_ARRIVO.md section 2): the
# lm-evaluation-harness on our models.
#
# SC6LM subclasses lm_eval's TemplateLM, so a request's context and continuation are split into tokens as for HFLM
# (TemplateLM._encode_pair: the trailing spaces of the context move to the continuation; an empty context becomes the
# prefix token). The model is m(x) -> (logits, aux) over at most SEQ = 512 tokens:
#   - loglikelihood: requests sorted by length, padded on the right (the model is causal: a position never sees the
#     padding after it), in fp32 as Pythia's evaluation (bf16 autocast, as in our own training, moves a request's
#     log-likelihood with the shape of its batch: the selftest prints both); a request longer than SEQ + 1
#     tokens is cut on the left, and the cut ones are counted (s.cut);
#   - loglikelihood_rolling: lm_eval's disjoint rolling windows (utils.get_rolling_token_windows, the prefix token,
#     max_seq_len SEQ), summed;
#   - generate_until: greedy; the whole window is run again for every new token (no cache); a row stops at the first
#     stop string, at the end-of-document token or at max_gen_toks.
# The tokenizer is an object with encode(bytes) -> ids and decode(ids) -> bytes (sc2's Bpe for phases 2-6 on code,
# sc6_data.Tok6 for phase 6).
#
#   python sc6_lm.py --selftest     on phase 4's e2k s0 (code, V = 2,048): loglikelihood batched against one request at
#                                   a time; rolling against sc2_train.eval_stream's bits over the same tokens;
#                                   generate_until against an argmax loop; the pair split against HFLM's rule
#   python sc6_lm.py --suite --model-kind phase4 --ckpt PATH --out FILE [--limit N]
#                                   the suite and the controls of sc6_pythia (per doc), as sc6_pythia's JSON
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SEQ = 512
RUNG1_DATA = "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data"
F4_E2K = "E:/SiliconLLM_Artifacts/sparse_capacity/f4/f4_e2k_s0/last.pt"

from lm_eval.api.model import TemplateLM  # noqa: E402
from lm_eval import utils as LU            # noqa: E402


class SC6LM(TemplateLM):
    def __init__(s, model, tok, dev, eot, batch=32, gen_batch=64, bf16=False):
        super().__init__()
        s.m = model.eval(); s.tok = tok; s.dev = dev; s._eot = eot; s.bs = batch; s.gbs = gen_batch; s.bf16 = bf16
        s.cut = 0; s.n_ll = 0

    @property
    def eot_token_id(s):
        return s._eot

    def tok_encode(s, string, **kw):
        return list(s.tok.encode(string.encode("utf-8")))

    def tok_decode(s, ids):
        return s.tok.decode(ids).decode("utf-8", errors="replace")

    @torch.no_grad()
    def _forward(s, rows):
        """rows: lists of ids (each at most SEQ). Returns the fp32 log-softmax (B, L, V) on the right-padded batch."""
        L = max(len(r) for r in rows)
        x = torch.zeros((len(rows), L), dtype=torch.long)
        for i, r in enumerate(rows):
            x[i, :len(r)] = torch.tensor(r, dtype=torch.long)
        x = x.to(s.dev)
        with torch.autocast(s.dev.type, dtype=torch.bfloat16, enabled=s.bf16):
            lg, _ = s.m(x)
        return torch.log_softmax(lg.float(), -1)

    def _loglikelihood_tokens(s, requests, disable_tqdm=False, **kw):
        items = []
        for k, (_, ctx, cont) in enumerate(requests):
            assert 0 < len(cont) <= SEQ, "a continuation longer than the window"
            whole = list(ctx) + list(cont)
            if len(whole) > SEQ + 1:
                s.cut += 1
            whole = whole[-(SEQ + 1):]
            items.append((k, whole[:-1], whole[1:], len(cont)))
        s.n_ll += len(items)
        order = sorted(range(len(items)), key=lambda i: -len(items[i][1]))
        out = [None] * len(items)
        for b0 in range(0, len(order), s.bs):
            idx = order[b0:b0 + s.bs]
            lp = s._forward([items[i][1] for i in idx])
            for j, i in enumerate(idx):
                _, inp, tgt, nc = items[i]
                n = len(inp); t = torch.tensor(tgt[n - nc:], device=s.dev)
                row = lp[j, n - nc:n]
                ll = float(row.gather(-1, t.view(-1, 1)).sum())
                greedy = bool((row.argmax(-1) == t).all())
                out[items[i][0]] = (ll, greedy)
        return out

    def loglikelihood_rolling(s, requests, disable_tqdm=False):
        res = []
        for (string,) in [r.args for r in requests]:
            win = list(map(LU.make_disjoint_window, LU.get_rolling_token_windows(
                token_list=s.tok_encode(string), prefix_token=s.prefix_token_id, max_seq_len=SEQ, context_len=1)))
            ll = s._loglikelihood_tokens([(None, c, t) for c, t in win])
            res.append(sum(x[0] for x in ll))
        return res

    @torch.no_grad()
    def generate_until(s, requests, disable_tqdm=False):
        out = [None] * len(requests)
        reqs = []
        for k, r in enumerate(requests):
            ctx, kw = r.args
            until = kw.get("until", [s.tok_decode([s.eot_token_id])])
            until = [until] if isinstance(until, str) else list(until)
            reqs.append((k, s.tok_encode(ctx), until, int(kw.get("max_gen_toks", 256))))
        order = sorted(range(len(reqs)), key=lambda i: -len(reqs[i][1]))
        for b0 in range(0, len(order), s.gbs):
            live = [dict(k=reqs[i][0], ids=list(reqs[i][1]), gen=[], until=reqs[i][2], mx=reqs[i][3]) for i in order[b0:b0 + s.gbs]]
            while live:
                rows = [r["ids"][-SEQ:] for r in live]
                lp = s._forward(rows)
                nxt = [int(lp[j, len(rows[j]) - 1].argmax()) for j in range(len(live))]
                keep = []
                for r, t in zip(live, nxt):
                    done = t == s.eot_token_id
                    if not done:
                        r["ids"].append(t); r["gen"].append(t)
                    text = s.tok_decode(r["gen"])
                    hits = [text.index(u) for u in r["until"] if u and u in text]
                    if hits:
                        text = text[:min(hits)]; done = True
                    if done or len(r["gen"]) >= r["mx"]:
                        out[r["k"]] = text
                    else:
                        keep.append(r)
                live = keep
        return out


# ------------------------------------------------------------------------------------------------------------ models
class BpeTok:
    """sc2's Bpe (phases 2-6 on code) as encode / decode."""
    def __init__(s, bpe):
        s.bpe = bpe

    def encode(s, b):
        return s.bpe.encode(b)

    def decode(s, ids):
        return b"".join(s.bpe.exp_bytes[i] for i in ids)


def load_phase4(dev, path=F4_E2K):
    import sc2_train as T, sc4_train as S4
    data = T.Data(RUNG1_DATA, 0)
    m, _, _ = S4.build_arm(S4.ARMS["e2k"], data.V, 0, dev)
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m.load_state_dict({k: v.to(dev) for k, v in ck["model"].items()})
    return m.eval(), BpeTok(data.bpe), 10, data                               # prefix: the newline byte (code, no EOT)


# ---------------------------------------------------------------------------------------------------------- selftest
def selftest(dev):
    import random
    import sc2_train as T
    from lm_eval.api.instance import Instance
    m, tok, eot, data = load_phase4(dev)
    lm = SC6LM(m, tok, dev, eot, batch=16)
    val = np.asarray(data.ids[data.ntr:data.ntr + 300_000], dtype=np.int64)
    rng = random.Random(1)
    reqs = []
    for _ in range(48):                                                       # contexts of 20-700 tokens: some are cut
        p = rng.randrange(0, len(val) - 800); nc = rng.randrange(20, 700); na = rng.randrange(1, 12)
        ctx = tok.decode(val[p:p + nc].tolist()).decode("utf-8", "replace")
        cont = tok.decode(val[p + nc:p + nc + na].tolist()).decode("utf-8", "replace")
        reqs.append(Instance(request_type="loglikelihood", doc={}, arguments=(ctx, cont), idx=0))
    reqs.append(Instance(request_type="loglikelihood", doc={}, arguments=("", " def f(x):"), idx=0))
    # (1) the wrapper at batch 1 against a scorer written out here (same shapes, so the same arithmetic): position bugs
    one = SC6LM(m, tok, dev, eot, batch=1).loglikelihood(reqs)
    indep = []
    for r in reqs:
        c, x = r.args
        ce, xe = ([eot], lm.tok_encode(x)) if c == "" else lm._encode_pair(c, x)
        ids = (ce + xe)[-(SEQ + 1):]
        with torch.no_grad():
            lg, _ = m(torch.tensor([ids[:-1]], device=dev))
        lp = torch.log_softmax(lg.float()[0], -1)
        tg = torch.tensor(ids[1:], device=dev)
        indep.append(float(lp[len(ids) - 1 - len(xe):].gather(-1, tg[len(ids) - 1 - len(xe):].view(-1, 1)).sum()))
    d_ind = max(abs(a[0] - b) for a, b in zip(one, indep))
    print(f"loglikelihood, batch 1 against the scorer written out: max |diff| {d_ind:.2e} nats")
    # (2) batch 16 against batch 1, beside a null twin (batch 1, every request padded by 37 more tokens): the bank's
    # activations are rounded to integers (sc2_model.act_q), so a 1e-7 change from another GEMM shape can move a value
    # by one step and the step travels through the layers; the batch must not move a request more than the null does
    batched = lm.loglikelihood(reqs)
    class _Pad(SC6LM):
        def _forward(s2, rows):
            return SC6LM._forward(s2, [r + [0] * 37 for r in rows])
    null = _Pad(m, tok, dev, eot, batch=1).loglikelihood(reqs)
    db = np.array([abs(a[0] - b[0]) for a, b in zip(batched, one)]); dn = np.array([abs(a[0] - b[0]) for a, b in zip(null, one)])
    g = sum(a[1] != b[1] for a, b in zip(batched, one))
    print(f"loglikelihood, fp32: batch 16 against 1, |diff| median {np.median(db):.2e} max {db.max():.3f} nats; null twin "
          f"median {np.median(dn):.2e} max {dn.max():.3f}; greedy flags differ {g}; cut {lm.cut} of {lm.n_ll}")
    x16 = SC6LM(m, tok, dev, eot, batch=16, bf16=True).loglikelihood(reqs)
    print(f"reading, bf16 autocast: batch 16 against fp32 batch 1, max |diff| {max(abs(a[0] - b[0]) for a, b in zip(x16, one)):.3f} nats")
    # the pair split of TemplateLM against HFLM's rule written out
    ok_pair = 0
    for r in reqs[:-1]:
        c, x = r.args
        n = len(c) - len(c.rstrip()); c2, x2 = (c[:-n], c[-n:] + x) if n else (c, x)
        w = lm.tok_encode(c2 + x2); ce = lm.tok_encode(c2)
        ok_pair += (lm._encode_pair(c, x) == (ce, w[len(ce):]))
    print(f"pair split: {ok_pair}/{len(reqs) - 1} as HFLM")
    # rolling against eval_stream over the same tokens: a text that encodes to exactly 8 windows; lm_eval's windows
    # (the prefix token, then each window conditioned on the token before it) are eval_stream's windows over
    # [prefix] + tokens, so the bits must agree up to the batching
    e = lm.tok_encode(tok.decode(val[1000:1000 + 8 * SEQ + 64].tolist()).decode("utf-8", "replace"))[:8 * SEQ]
    text = tok.decode(e).decode("utf-8", "replace"); e2 = lm.tok_encode(text)
    ri = [Instance(request_type="loglikelihood_rolling", doc={}, arguments=(text,), idx=0)]
    rl = SC6LM(m, tok, dev, eot, batch=16, bf16=True).loglikelihood_rolling(ri)[0]  # eval_stream runs in bf16
    rl32 = lm.loglikelihood_rolling(ri)[0]
    ev = T.eval_stream(m, np.asarray([eot] + e2, dtype=np.int64), data.el, dev, 8)
    bits_rl, bits_ev = -rl / math.log(2), ev["bpb"] * ev["bytes"]
    rel_roll = abs(bits_rl - bits_ev) / bits_ev
    print(f"rolling: {len(e2)} tokens (round trip {'stable' if e2 == e else 'NOT stable'}), {bits_rl:.1f} bits against "
          f"eval_stream's {bits_ev:.1f} over {ev['tokens']} tokens, relative {rel_roll:.2e}; in fp32 {-rl32 / math.log(2):.1f} bits")
    # generate_until against an argmax loop
    gens = [Instance(request_type="generate_until", doc={}, arguments=(tok.decode(val[p:p + 200].tolist()).decode("utf-8", "replace"),
                     dict(until=["\n\n"], max_gen_toks=24)), idx=0) for p in range(5000, 25000, 1000)]
    got = lm.generate_until(gens)
    same = 0
    for r, gtxt in zip(gens, got):
        ids = lm.tok_encode(r.args[0]); gen = []
        for _ in range(24):
            lp = lm._forward([ids[-SEQ:]]); t = int(lp[0, len(ids[-SEQ:]) - 1].argmax()); ids.append(t); gen.append(t)
            txt = lm.tok_decode(gen)
            if "\n\n" in txt:
                txt = txt[:txt.index("\n\n")]; break
        same += txt == gtxt
    print(f"generate_until: {same}/{len(gens)} equal to the argmax loop at batch 1 (a position bug gives ~0; rounding, a few)")
    ok = (d_ind < 1e-4 and np.median(db) <= 3 * np.median(dn) + 1e-4 and db.max() <= 3 * dn.max() + 1e-3
          and ok_pair == len(reqs) - 1 and same >= 15 and lm.cut > 0 and len(e2) == 8 * SEQ and rel_roll < 1e-6)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda")
    if a.selftest:
        sys.exit(0 if selftest(dev) else 1)


if __name__ == "__main__":
    main()
