#!/usr/bin/env python3
# Sparse Capacity, phase 6 (docs/research/SPARSE_CAPACITY/F6_PROTOCOL.md section 2): the text of the run.
#
# The source is the Comma v0.1 training mix of the Common Pile v0.1 (Kandpal et al. 2025), the Hugging Face dataset
# common-pile/comma_v0.1_training_dataset: one folder per source, 64 gzipped JSON-lines chunks each (128 for wikiteam),
# one field per record ("text").
#
#   --plan       per source: the quota in text bytes, in proportion to the main stage's effective tokens of the dataset
#                card (CARD below), and the chunks to download (seeded), from the file list of the Hub -> plan.json
#   --download   the planned chunks -> RAW, with their SHA-256 (resumable: a chunk with the right size is kept)
#   --sample     every planned chunk read whole; a document is kept when its hash falls under the source's fraction
#                (quota / text bytes downloaded), and held out when its hash says so (HOLD_MOD) -> train.docs (the
#                sources one after the other), val.docs (in a seeded hash order); 4-byte length + UTF-8 bytes per document
#   --tokenizer  byte-level BPE, V = 8,192 (256 bytes, 7,935 merges, one end-of-document token), trained with the
#                tokenizers library on TOK_BYTES of the training split. Pre-tokenization PRETOK: GPT-2's pattern (the
#                leading space joins the next word) with every digit a piece of its own, and a space joined to letters
#                only (not to digits or punctuation): a digit is always its byte token (48-57), and a probe's prefix and
#                answer split the same apart as together, as the probes require (sc_aff, sc_dr2_books, sc_dr3_named
#                check_tokens; the K line's alignment) -> tok.json (the library's file) and bpe8192.bin (sc2's Bpe
#                format: ids 0-255 are the bytes, 256 + r the merge of rank r; END_ID the end of a document)
#   --encode     both splits -> train.u16, val.u16 (END_ID after every document) and meta.json
#   --check      our own encoder (the regex pre-tokenization, then the greedy lowest-rank merges of sc2's Bpe) against
#                the library on documents of the held-out split: the ids must be equal
#   --all        plan, download, sample, tokenizer, encode, check
import argparse, gzip, hashlib, json, os, random, struct, sys, time, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase62"))
from cartography import Bpe  # noqa: E402

REPO = "common-pile/comma_v0.1_training_dataset"
HUB = "https://huggingface.co"
OUT = "E:/SiliconLLM_Artifacts/sparse_capacity/f6/data"
SEED = 6
TOTAL_BYTES = 25_000_000_000        # text bytes of the sample, both splits
HOLD_MOD = 200                      # a document whose hash is 0 mod 200 is held out (0.5%)
TOK_BYTES = 1_000_000_000           # the tokenizer's training text
V = 8192
END_ID = V - 1
RATIO_PLAN = 2.2                    # assumed text / gzip ratio when planning (the sample uses the measured one)
PRETOK = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+|\p{N}|[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""    # GPT-2's: digits apart,
                                                                                     # a space joins letters only
# The main stage of Comma v0.1-1T on the dataset card: source -> (tokens in B, repeats, effective tokens in B).
CARD = {
    "arxiv_abstracts": (0.57, 6, 3.4), "arxiv_papers": (6.0, 6, 35.8), "biodiversity_heritage_library": (9.8, 0.25, 2.5),
    "caselaw_access_project": (19.7, 1, 19.7), "cccc": (15.2, 6, 91.4), "data_provenance_initiative": (0.92, 6, 5.5),
    "doab": (3.0, 6, 18.2), "foodista": (0.025, 6, 0.15), "github_archive": (11.0, 6, 66.1),
    "library_of_congress": (9.5, 0.25, 2.4), "libretexts": (0.093, 6, 0.56), "news": (0.064, 6, 0.38),
    "oercommons": (0.012, 6, 0.07), "peS2o": (43.3, 6, 260.0), "pre_1929_books": (12.4, 1, 12.4),
    "pressbooks": (0.14, 6, 0.86), "project_gutenberg": (5.7, 1, 5.7), "public_domain_review": (0.0017, 6, 0.010),
    "pubmed": (36.6, 1, 36.6), "python_enhancement_proposals": (0.0027, 6, 0.016), "regulations": (1.4, 6, 8.2),
    "stackexchange": (23.9, 6, 143.2), "stackv2_edu": (67.8, 2, 135.5), "stackv2_html": (1.2, 2, 2.5),
    "ubuntu_irc": (1.9, 6, 11.1), "uk_hansard": (2.3, 6, 14.0), "usgpo": (8.8, 0.25, 2.2), "uspto": (157.4, 0.25, 39.4),
    "wikimedia": (15.8, 6, 94.7), "wikiteam": (4.3, 4, 17.2),
}
# Dropped (F6_PROTOCOL.md section 2): youtube (4.7, 1, 4.7), speech transcribed by Whisper (Kandpal et al. 2025, B.9).
# The plan of 2026-12-31 was drawn with it (it is the last source in order, so the other draws are the same); the
# sample takes its quotas from CARD and skips what is not in it.


def h64(b):
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def hub_tree(folder):
    url = f"{HUB}/api/datasets/{REPO}/tree/main/{folder}?recursive=true"
    with urllib.request.urlopen(url, timeout=120) as r:
        return [x for x in json.load(r) if x["type"] == "file"]


def plan(out):
    eff = sum(v[2] for v in CARD.values())
    rng = random.Random(SEED)
    rows = {}
    for src in sorted(CARD):
        files = sorted(hub_tree(src), key=lambda x: x["path"])
        quota = TOTAL_BYTES * CARD[src][2] / eff
        per = sum(f["size"] for f in files) / len(files) * RATIO_PLAN           # text bytes of a mean chunk, planned
        k = min(len(files), max(1, int(np.ceil(quota / per))))
        pick = sorted(rng.sample(range(len(files)), k))
        rows[src] = dict(quota_bytes=int(quota), share=CARD[src][2] / eff, n_files=len(files),
                         files=[dict(path=files[i]["path"], size=files[i]["size"], oid=files[i].get("oid")) for i in pick])
    tot = sum(f["size"] for r in rows.values() for f in r["files"])
    json.dump(dict(repo=REPO, seed=SEED, total_bytes=TOTAL_BYTES, ratio_plan=RATIO_PLAN, sources=rows,
                   download_bytes=tot), open(os.path.join(out, "plan.json"), "w"), indent=1)
    for s, r in rows.items():
        print(f"  {s:30s} share {r['share']:.4f} quota {r['quota_bytes'] / 1e9:6.2f} GB  chunks {len(r['files'])}/{r['n_files']}")
    print(f"plan: {tot / 1e9:.2f} GB to download")


def download(out):
    pl = json.load(open(os.path.join(out, "plan.json")))
    raw = os.path.join(out, "raw"); os.makedirs(raw, exist_ok=True)
    shas = {}
    for src, r in pl["sources"].items():
        for f in r["files"]:
            dst = os.path.join(raw, f["path"].replace("/", "__"))
            if not (os.path.exists(dst) and os.path.getsize(dst) == f["size"]):
                url = f"{HUB}/datasets/{REPO}/resolve/main/{f['path']}"
                for attempt in range(12):                                            # the line may drop for hours:
                    try:                                                             # waits of 1, 2, 4 ... 30 min
                        urllib.request.urlretrieve(url, dst + ".part"); os.replace(dst + ".part", dst); break
                    except Exception as e:                                          # noqa: BLE001
                        w = min(1800, 60 * 2 ** attempt)
                        print(f"  retry {attempt + 1} in {w} s, {f['path']}: {e}", flush=True); time.sleep(w)
                if not os.path.exists(dst) or os.path.getsize(dst) != f["size"]:
                    sys.exit(f"ERROR: {f['path']} is missing or not {f['size']} bytes after the retries")
            shas[f["path"]] = sha256(dst)
            print(f"  {f['path']} {f['size'] / 1e6:.0f} MB {shas[f['path']][:12]}", flush=True)
    json.dump(shas, open(os.path.join(out, "raw_sha256.json"), "w"), indent=1)


def read_chunk(path):
    with gzip.open(path, "rb") as f:
        for line in f:
            t = json.loads(line)["text"]
            if t:
                yield t.encode("utf-8")


def write_doc(f, b):
    f.write(struct.pack("<I", len(b))); f.write(b)


def read_docs(path):
    with open(path, "rb") as f:
        while True:
            n = f.read(4)
            if not n:
                return
            yield f.read(struct.unpack("<I", n)[0])


def sample(out):
    pl = json.load(open(os.path.join(out, "plan.json")))
    raw = os.path.join(out, "raw")
    stats, parts = {}, {"train": [], "val": []}
    tmp = os.path.join(out, "tmp"); os.makedirs(tmp, exist_ok=True)
    eff = sum(v[2] for v in CARD.values())
    for src, r in pl["sources"].items():
        if src not in CARD:
            print(f"  {src}: not in the mix, skipped"); continue
        r = dict(r, quota_bytes=int(TOTAL_BYTES * CARD[src][2] / eff))
        paths = [os.path.join(raw, f["path"].replace("/", "__")) for f in r["files"]]
        have = sum(len(b) for p in paths for b in read_chunk(p))                      # first pass: the text bytes
        frac = min(1.0, r["quota_bytes"] / have)
        cut = int(frac * 2 ** 64)
        kept = dict(train=0, val=0); nd = dict(train=0, val=0)
        fs = {k: open(os.path.join(tmp, f"{src}.{k}"), "wb") for k in ("train", "val")}
        for p in paths:
            for b in read_chunk(p):
                h = h64(b)
                if h64(b"keep" + b) >= cut:
                    continue
                k = "val" if h % HOLD_MOD == 0 else "train"
                write_doc(fs[k], b); kept[k] += len(b); nd[k] += 1
        for f in fs.values():
            f.close()
        stats[src] = dict(text_bytes_downloaded=have, fraction=frac, bytes=kept, docs=nd, under_quota=have < r["quota_bytes"])
        if have < r["quota_bytes"]:
            print(f"  WARNING: {src} has {have / 1e9:.2f} GB of text against a quota of {r['quota_bytes'] / 1e9:.2f} GB")
        print(f"  {src:30s} downloaded {have / 1e9:6.2f} GB  fraction {frac:.3f}  kept {sum(kept.values()) / 1e9:6.2f} GB", flush=True)
    with open(os.path.join(out, "train.docs"), "wb") as fo:                          # the training split: the sources
        for src in stats:                                                    # one after the other (the runner
            with open(os.path.join(tmp, f"{src}.train"), "rb") as f:                 # draws windows at random places)
                for blk in iter(lambda: f.read(1 << 24), b""):
                    fo.write(blk)
    docs = [b for src in stats for b in read_docs(os.path.join(tmp, f"{src}.val"))]
    docs.sort(key=lambda b: h64(b"order" + b))                                       # the held-out split: a seeded
    with open(os.path.join(out, "val.docs"), "wb") as fo:                            # hash order, so that any prefix
        for b in docs:                                                               # mixes the sources
            write_doc(fo, b)
    print(f"  train: {sum(v['docs']['train'] for v in stats.values())} documents, val: {len(docs)}")
    for p in os.listdir(tmp):
        os.remove(os.path.join(tmp, p))
    os.rmdir(tmp)
    json.dump(stats, open(os.path.join(out, "sample.json"), "w"), indent=1)


def train_tokenizer(out):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    tok = Tokenizer(models.BPE())
    from tokenizers import Regex
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(PRETOK), behavior="isolated"),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=V, min_frequency=2, special_tokens=["<|endoftext|>"], show_progress=False,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    total = os.path.getsize(os.path.join(out, "train.docs"))
    cut = int(min(1.0, TOK_BYTES / total) * 2 ** 64)

    def it():
        for b in read_docs(os.path.join(out, "train.docs")):
            if h64(b"tok" + b) < cut:
                yield b.decode("utf-8")
    tok.train_from_iterator(it(), trainer=tr)
    tok.save(os.path.join(out, "tok.json"))
    bpe, remap = export_bpe(tok)
    bpe.save(os.path.join(out, f"bpe{V}.bin")); np.save(os.path.join(out, "remap.npy"), remap)
    print(f"tokenizer: {bpe.nmerge} merges, V = {V}")


def byte_decoder():
    """The inverse of GPT-2's bytes_to_unicode (the ByteLevel alphabet of the tokenizers library)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def export_bpe(tok):
    """The library's vocabulary and merges in sc2's Bpe format, and the map from the library's ids to ours."""
    js = json.loads(tok.to_str())
    vocab = js["model"]["vocab"]; merges = js["model"]["merges"]
    merges = [m.split(" ") if isinstance(m, str) else m for m in merges]
    bd = byte_decoder()
    ours = {}
    for ch, b in bd.items():
        ours[ch] = b
    mA, mB = [], []
    for r, (a, b) in enumerate(merges):
        mA.append(ours[a]); mB.append(ours[b]); ours[a + b] = 256 + r
    remap = np.full(len(vocab), -1, dtype=np.int64)
    for t, i in vocab.items():
        remap[i] = END_ID if t == "<|endoftext|>" else ours[t]
    assert (remap >= 0).all() and len(set(remap.tolist())) == len(remap) == V, "the library's vocabulary is not V ids"
    return Bpe(len(mA), mA, mB), remap


class Tok6:
    """The phase 6 tokenizer for the runner and the probes: encode(bytes) -> our ids (the library, remapped), decode,
    exp_len (bytes per id; the end of a document counts one byte, like a separator)."""
    def __init__(s, data_dir):
        from tokenizers import Tokenizer
        s.tok = Tokenizer.from_file(os.path.join(data_dir, "tok.json"))
        s.remap = np.load(os.path.join(data_dir, "remap.npy"))
        s.bpe = Bpe.load(os.path.join(data_dir, f"bpe{V}.bin"))
        s.V = V; s.exp_len = s.bpe.exp_len + [1]
        assert len(s.exp_len) == V

    def encode(s, buf):
        return s.remap[np.asarray(s.tok.encode(buf.decode("utf-8")).ids, dtype=np.int64)].tolist()

    def encode_batch(s, texts):
        return [s.remap[np.asarray(e.ids, dtype=np.int64)] for e in s.tok.encode_batch(texts)]

    def decode(s, ids):
        return b"".join(s.bpe.exp_bytes[i] if i != END_ID else b"" for i in ids)


def encode(out):
    t6 = Tok6(out)
    meta = dict(V=V, end_id=END_ID, tokenizer_sha256=sha256(os.path.join(out, "tok.json")), splits={})
    for k in ("train", "val"):
        path = os.path.join(out, f"{k}.u16")
        ntok = nbytes = nd = 0
        with open(path + ".tmp", "wb") as fo:
            batch = []
            for b in list_or_stream(os.path.join(out, f"{k}.docs")):
                batch.append(b.decode("utf-8")); nbytes += len(b); nd += 1
                if len(batch) == 4096:
                    ntok += flush(t6, batch, fo); batch = []
            if batch:
                ntok += flush(t6, batch, fo)
        os.replace(path + ".tmp", path)
        meta["splits"][k] = dict(tokens=ntok, text_bytes=nbytes, docs=nd, bytes_per_token=nbytes / ntok, sha256=sha256(path))
        print(f"  {k}: {nd} docs, {nbytes / 1e9:.2f} GB, {ntok / 1e9:.3f} G tokens, {nbytes / ntok:.3f} bytes per token", flush=True)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)


def list_or_stream(path):
    yield from read_docs(path)


def flush(t6, batch, fo):
    n = 0
    for ids in t6.encode_batch(batch):
        a = np.empty(len(ids) + 1, dtype=np.uint16); a[:-1] = ids; a[-1] = END_ID
        fo.write(a.tobytes()); n += len(a)
    return n


def check(out, ndocs=2000):
    import regex
    t6 = Tok6(out); pat = regex.compile(PRETOK)
    bad = 0; n = 0; ntok = 0
    for b in read_docs(os.path.join(out, "val.docs")):
        lib = t6.encode(b)
        own = []
        for piece in pat.findall(b.decode("utf-8")):
            own.extend(t6.bpe._encode_chunk(list(piece.encode("utf-8"))))
        bad += lib != own; n += 1; ntok += len(lib)
        if n >= ndocs:
            break
    print(f"check: {n} held-out documents, {ntok} tokens, {bad} different")
    if bad:
        sys.exit("ERROR: our encoder differs from the library")
    pr = probes(t6)
    json.dump(dict(encoder=dict(docs=n, tokens=ntok, different=bad), probes=pr), open(os.path.join(out, "check.json"), "w"), indent=1)
    if pr["bad_total"]:
        sys.exit("ERROR: a probe's token contract fails with this tokenizer")
    return dict(docs=n, tokens=ntok, different=bad)


def probes(t6, T_tokens=2.4e9, k_share=0.04, k_sizes=(16384, 65536, 262144), seq=513):
    """The probes' token contracts with this tokenizer (sc_aff, sc_dr2_books, sc_proc: digits are their byte tokens and
    a prefix and its answer split the same apart as together; the K line too), and the K exposures per entry at T."""
    import random
    sys.path.insert(0, HERE)
    import sc_aff as A, sc_dr2_books as NB, sc_proc as PP, sc2_probes as PR
    enc = lambda txt: t6.encode(txt.encode())
    rng = random.Random(0); kbad = 0; klen = []
    for _ in range(3000):
        nm = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(5)); num = rng.randrange(10_000_000, 100_000_000)
        pre, ans = enc(PR.k_prefix(nm)), enc(PR.k_answer(num))
        kbad += pre + ans != enc(PR.k_prefix(nm) + PR.k_answer(num)) or ans[:8] != [48 + int(c) for c in str(num)]
        klen.append(len(pre) + len(ans))
    out = dict(aff=A.check_tokens(enc), dr2=NB.check_tokens(enc), p=PP.check_tokens(enc), k=kbad,
               k_tokens_per_line=float(np.mean(klen)))
    out["bad_total"] = out["aff"] + out["dr2"] + out["p"] + out["k"]
    lines = T_tokens * k_share / out["k_tokens_per_line"]
    out["k_exposures_at"] = dict(T_tokens=T_tokens, per_entry={str(n): lines / len(k_sizes) / n for n in k_sizes})
    print("probes:", json.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    for a in ("plan", "download", "sample", "tokenizer", "encode", "check", "all"):
        ap.add_argument(f"--{a}", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    steps = [s for s in ("plan", "download", "sample", "tokenizer", "encode", "check") if getattr(a, s) or a.all]
    for s in steps:
        t0 = time.time(); print(f"== {s}", flush=True)
        dict(plan=plan, download=download, sample=sample, tokenizer=train_tokenizer, encode=encode, check=check)[s](a.out)
        print(f"== {s} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
