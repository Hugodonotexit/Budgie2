"""Draws docs/structure.svg from config.json. Standard library only:
    python docs/make_structure_diagram.py [path/to/config.json]

Top: the layer stack (embedding, Engram injections, the blocks with their KV sharing, the head); then one layer; then
one card per mixer kind with a strip of what a query at the right end can read; the decoding cache per token.
Every number comes from the config, so re-run this after changing a default."""

import json
import pathlib
import sys
from xml.sax.saxutils import escape

ROOT = pathlib.Path(__file__).resolve().parents[1]
cfg = json.loads(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "config.json").read_text())
TYPES, PATTERN, NB = cfg["mixer_types"], cfg["block_pattern"], cfg["num_blocks"]
d, H = cfg["hidden_size"], cfg["num_attention_heads"]
N_LAYERS = len(PATTERN) * NB
SHARE = {int(r): o for r, o in cfg["kv_share"].items()}
ENGRAM = cfg["engram_layers"] if cfg.get("engram_orders") else []

W = 880          # GitHub shows a README image at most ~880 px wide: drawn at that size, nothing is scaled down
INK, MUTED = "#0f172a", "#475569"
FONT = "DejaVu Sans, Helvetica, Arial, sans-serif"
COLORS = {"kda": ("#dcfce7", "#16a34a"), "attention_short": ("#dbeafe", "#2563eb"), "csa": ("#fef3c7", "#d97706"),
          "hca": ("#ffedd5", "#ea580c"), "attention_long": ("#ede9fe", "#7c3aed")}
PLAIN, FFN, ENG = ("#f1f5f9", "#64748b"), ("#f8fafc", "#94a3b8"), ("#fce7f3", "#db2777")
out, problems = [], []


def color(kind):
    spec = TYPES[kind]
    if spec["mixer"] == "attention":
        reach = None if spec["window"] is None else spec["window"] * spec["dilation"]
        return COLORS["attention_long" if reach is None or reach > 65536 else "attention_short"]
    return COLORS[spec["mixer"]]


def rect(x, y, w, h, colors=PLAIN, rx=7, dash=False, sw=1.5):
    fill, stroke = colors
    dd = ' stroke-dasharray="6 4"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dd}/>')


def text(x, y, s, size=12, weight="normal", anchor="middle", fill=INK, fit=None):
    if fit and len(s) * size * 0.56 > fit:
        problems.append(f"text too wide for {fit:.0f}px: {s!r}")
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{escape(s)}</text>')


def box(x, y, w, h, lines, colors=PLAIN, size=14, weight="bold"):
    rect(x, y, w, h, colors)
    first = y + h / 2 - (len(lines) - 1) * (size + 5) / 2 + size * 0.35
    for i, line in enumerate(lines):
        text(x + w / 2, first + i * (size + 5), line, size, weight if i == 0 else "normal", fit=w - 12)


def arrow(x1, y1, x2, y2, col=MUTED, dash=False):
    dd = ' stroke-dasharray="5 4"' if dash else ""
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="1.8"{dd} marker-end="url(#a)"/>')


def k(n):
    """Token counts in k / M, rounded (a dilated reach is (window - 1) * dilation + 1: 524,285 shows as 512k)."""
    if n is None:
        return "all"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.3g}M"
    return f"{round(n / 1024)}k" if n >= 1000 else f"{n:,}"


SHORT_REACH = 65536   # windowed attention reaching at most this far keeps a fixed-size ring, not a per-token cache


def summary(kind):
    """One-line description of a kind for the stack."""
    s = TYPES[kind]
    if s["mixer"] == "kda":
        return f"{kind}  {cfg['kda_heads']} x {cfg['kda_head_dim']}, per-channel decay"
    if s["mixer"] == "attention":
        reach = None if s["window"] is None else (s["window"] - 1) * s["dilation"] + 1
        return f"{kind}  w {k(s['window'])} d{s['dilation']} (reach {k(reach)}), {s['kv_heads']} KV x {s['head_dim']}"
    if s["mixer"] == "csa":
        return f"{kind}  {s['compress']}:1 overlap, top {s['top_k']} + last {s['window']}"
    return f"{kind}  {s['compress']}:1, all entries + last {s['window']}"


def reach_of(s):
    return None if s["window"] is None else (s["window"] - 1) * s["dilation"] + 1


def ring_bytes(kind):
    """A short windowed kind's fixed cache per owner layer: K/V of the tokens it can still see (bf16)."""
    s = TYPES[kind]
    return (reach_of(s) - 1) * 2 * s["kv_heads"] * s["head_dim"] * 2


def cache_per_token(kind):
    """Bytes per token one owner layer of this kind adds (bf16), past every short window; 0 for a fixed-size cache."""
    s = TYPES[kind]
    if s["mixer"] == "attention":
        r = reach_of(s)
        return 0 if r is not None and r <= SHORT_REACH else 2 * s["kv_heads"] * s["head_dim"] * 2
    if s["mixer"] in ("csa", "hca"):
        return (s["head_dim"] + (s["index_dim"] if s["mixer"] == "csa" else 0)) * 2 / s["compress"]
    return 0


# ------------------------------------------------------------------ title
M = 24                     # margin
CW = W - 2 * M             # content width
text(M, 36, f"Budgie 2: {N_LAYERS} layers, width {d}, {H} query heads", 22, "bold", "start", fit=CW)
text(M, 60, "every layer: x += mixer(norm(x)), then x += ffn(norm(x))", 14, anchor="start", fill=MUTED, fit=CW)

# ------------------------------------------------------------------ the stack
y = 82
widths = [d // cfg["adaptive_div"] ** i for i in range(len(cfg["adaptive_cutoffs"]) + 1)]
box(M, y, CW, 52, ["Adaptive embedding", f"{cfg['vocab_size']:,} tokens by frequency rank, clusters "
                   + " / ".join(map(str, widths)) + " wide"])
y += 52
BX, BW = M, 520            # the blocks; Engram and the sharing arrows sit to their right
SIDE_X = BX + BW + 28
SIDE_W = W - M - SIDE_X
arrow(BX + BW / 2, y, BX + BW / 2, y + 26)
y += 26
row_h = 31
rect(BX, y, BW, 38 + row_h * len(PATTERN) + 8, ("#ffffff", "#334155"), sw=2)
text(BX + 14, y + 26, "Block 1  (owns the shared K/V)", 15, "bold", "start")
ry = y + 38
row_y = {}
for pos, kind in enumerate(PATTERN):
    rect(BX + 10, ry, BW - 20, row_h - 5, color(kind), rx=5, sw=1.2)
    text(BX + 22, ry + 18, summary(kind), 13.5, "normal", "start", fit=BW - 40)
    row_y[pos] = ry + 13
    ry += row_h
if ENGRAM:   # the memory vectors, computed once from the token ids, read through a gate at each injection point
    orders = cfg["engram_orders"]
    text(SIDE_X, row_y[0] + 5, f"<- Engram read (layer {ENGRAM[0]})", 13.5, "bold", "start", fill=ENG[1], fit=SIDE_W)
    ey = row_y[0] + 40
    box(SIDE_X, ey, SIDE_W, 92, ["Engram memory", f"{orders[0]}-{orders[-1]}-grams, {cfg['engram_heads']} hash heads",
                                  f"{len(orders)} tables x {cfg['engram_buckets'] // 1024}k x {cfg['engram_dim']}",
                                  "gated read into the stream"], ENG, 13)
    arrow(SIDE_X + 50, ey, SIDE_X + 50, row_y[0] + 12, col=ENG[1], dash=True)
y = ry + 8

shared_pos = sorted({r % len(PATTERN) for r in SHARE if r // len(PATTERN) == 1})
y += 16
rect(BX, y, BW, 58, ("#ffffff", "#334155"), sw=2)
text(BX + 14, y + 24, "Block 2  (the same ten kinds)", 15, "bold", "start")
names = " and ".join(PATTERN[p] for p in shared_pos) or "nothing"
text(BX + 14, y + 46, f"its {names} read block 1's K/V, with their own queries", 13.5, "normal", "start", fit=BW - 28)
for p in shared_pos:
    out.append(f'<path d="M {BX + BW - 10} {row_y[p]} C {BX + BW + 90} {row_y[p]}, {BX + BW + 90} {y + 29}, {BX + BW} {y + 29}" '
               f'fill="none" stroke="{color(PATTERN[p])[1]}" stroke-width="2" stroke-dasharray="6 4" marker-end="url(#a)"/>')
if shared_pos:
    text(BX + BW + 96, (row_y[shared_pos[0]] + y + 29) / 2 + 5, "K/V shared", 13, "bold", "start", fill=MUTED, fit=SIDE_W)
y += 58
rest = [i for i in ENGRAM if i >= 2 * len(PATTERN)]
y += 16
box(BX, y, BW, 58, [f"Blocks 3-{NB}: {NB // 2 - 1} more pairs like 1 and 2",
                    ("Engram read again before layers " + " and ".join(map(str, rest))) if rest else ""], PLAIN, 14)
y += 58
arrow(BX + BW / 2, y, BX + BW / 2, y + 26)
y += 26
box(M, y, CW, 52, ["RMSNorm, then adaptive softmax tied to the embedding",
                   f"log-probabilities, logits soft-capped at {cfg['logit_softcap']:g}"])
y += 52

# legend: layer counts
y += 34
text(M, y, "Layers in the model", 16, "bold", "start")
y += 10
counts = {}
for kind in PATTERN:
    counts[kind] = counts.get(kind, 0) + NB
col_w = CW / 2
for j, (kind, n) in enumerate(counts.items()):
    cx, cy = M + (j % 2) * col_w, y + (j // 2) * 26
    readers = sum(1 for r in SHARE if PATTERN[r % len(PATTERN)] == kind)
    rect(cx, cy + 6, 18, 15, color(kind), rx=3, sw=1.2)
    extra = f", {readers} reuse another's K/V" if readers else ""
    text(cx + 28, cy + 19, f"{kind}: {n} layers{extra}", 14, "normal", "start", fit=col_w - 34)
y += ((len(counts) + 1) // 2) * 26 + 10

# ------------------------------------------------------------------ one layer
y += 30
text(M, y, "One layer", 18, "bold", "start")
y += 14
hid = cfg["intermediate_size"]
ffn = f"{hid[0]} x {len(hid)}" if len(set(map(str, hid))) == 1 else " > ".join(map(str, hid))
bw = [170, 44, CW - 170 - 44 - 48]
box(M, y, bw[0], 40, ["norm -> mixer"], PLAIN, 14)
arrow(M + bw[0], y + 20, M + bw[0] + 24, y + 20)
box(M + bw[0] + 24, y, bw[1], 40, ["+"], PLAIN, 18)
arrow(M + bw[0] + 24 + bw[1], y + 20, M + bw[0] + 48 + bw[1], y + 20)
box(M + bw[0] + 48 + bw[1], y, bw[2], 40, [f"norm -> conv {cfg['ffn_conv_kernel']} -> FFN {d} > {ffn} > {d} -> +"], FFN, 14)
y += 40 + 26
text(M, y, "Attention kinds: depthwise causal convs before Q and K/V, QK-norm, a learned sink per head.", 13.5,
     anchor="start", fill=MUTED, fit=CW)
y += 16

# ------------------------------------------------------------------ one card per kind, with what a query reads
y += 26
text(M, y, "What each kind reads (a query at the right end of the strip, one cell per token)", 18, "bold", "start", fit=CW)
y += 16
CELLS, CELL = 64, (CW - 28) / 64


def strip(x, yy, seen, pooled=None):
    """CELLS tokens, the query at the right end: seen(i) for i tokens back."""
    for c in range(CELLS):
        kind = seen(CELLS - 1 - c)
        fill = {"exact": "#2563eb", "pooled": "#d97706", "picked": "#b45309", "state": "#16a34a",
                None: "#e2e8f0"}[kind if not isinstance(kind, tuple) else kind[0]]
        op = kind[1] if isinstance(kind, tuple) else 1.0
        out.append(f'<rect x="{x + c * CELL:.1f}" y="{yy}" width="{CELL - 1.5:.1f}" height="18" rx="2" fill="{fill}" fill-opacity="{op:.2f}"/>')
    if pooled:
        for start in range(0, CELLS, pooled):
            out.append(f'<rect x="{x + start * CELL:.1f}" y="{yy - 2}" width="{pooled * CELL - 1.5:.1f}" height="22" rx="3" '
                       f'fill="none" stroke="#92400e" stroke-width="1"/>')


def card(kind, lines, seen, pooled=None, note=""):
    global y
    h = 40 + 21 * len(lines) + 34 + (20 if note else 0)
    rect(M, y, CW, h, color(kind), rx=9, sw=1.8)
    text(M + 14, y + 27, kind, 17, "bold", "start")
    bpt = cache_per_token(kind)
    if bpt:
        tag = f"cache: {bpt:g} B per token per owner layer"
    elif TYPES[kind]["mixer"] == "attention":
        tag = f"cache: a ring of the last {k(reach_of(TYPES[kind]))} tokens, {ring_bytes(kind) / 2**20:.1f} MiB per layer"
    else:
        tag = "cache: a fixed-size state"
    text(M + CW - 14, y + 27, tag, 13.5, "normal", "end", fill=MUTED)
    for i, line in enumerate(lines):
        text(M + 14, y + 52 + 21 * i, line, 14, "normal", "start", fit=CW - 28)
    sy = y + 40 + 21 * len(lines) + 6
    strip(M + 14, sy, seen, pooled)
    if note:
        text(M + CW - 14, sy + 40, note, 12.5, "normal", "end", fill=MUTED, fit=CW - 28)
    y += h + 14


for kind in dict.fromkeys(PATTERN):
    s = TYPES[kind]
    if s["mixer"] == "kda":
        lo, hi = cfg["kda_half_life_range"]
        card(kind, [f"{cfg['kda_heads']} heads x {cfg['kda_head_dim']}:  S <- Diag(e^-lam) S + beta k (v - k^T S)^T,  o = q^T S",
                    f"decay per token, head and key channel; half-lives {k(int(lo))} to {k(int(hi))} tokens across all KDA heads",
                    f"no positions; the state restarts at each <|endoftext|>; cached as {cfg['kda_state_dtype']}"],
             lambda b: ("state", max(0.12, 0.96 ** b)), note="every earlier token, fading, held in one state per head")
    elif s["mixer"] == "attention":
        win, dil = s["window"], s["dilation"]
        reach = None if win is None else (win - 1) * dil + 1
        ext = "stretched by rope_extension" if s["extend"] else "never stretched"
        desc = f"window {k(win)}" + (f" at dilation {dil}: reach {k(reach)} tokens" if dil > 1 else ", every token")
        card(kind, [f"{desc};  {s['kv_heads']} KV head{'s' if s['kv_heads'] > 1 else ''} x {s['head_dim']}",
                    f"RoPE on {s['rope_dims']} of {s['head_dim']} dims ({ext})"],
             lambda b, dil=dil: "exact" if b % dil == 0 else None,
             note=f"the pattern goes on to {k(reach)} tokens back" if reach is None or reach > CELLS else "")
    else:
        m, w = s["compress"], s["window"]
        csa = s["mixer"] == "csa"
        lines = [f"every {m} tokens -> one {s['head_dim']}-dim entry, used as key and value"
                 + (" (pooled over 2 blocks)" if s["overlap"] else ""),
                 f"a query reads {'the top ' + str(s['top_k']) + ' entries' if csa else 'every entry'}"
                 f" + the last {w} tokens + a sink",
                 f"RoPE on {s['rope_dims']} of {s['head_dim']} dims; the output is rotated back"]
        if csa:
            lines.append(f"indexer: {s['index_heads']} heads x {s['index_dim']}, sum_h w relu(q.k), trained only by its KL loss")
        shown_m = m if m <= 16 else 16
        shown_w = min(w, 12)
        picked = {3, 6, 8, 11} if csa else None

        def seen(b, shown_m=shown_m, shown_w=shown_w, picked=picked):
            if b < shown_w:
                return "exact"
            blk = (CELLS - 1 - b) // shown_m
            if (blk + 1) * shown_m > CELLS:                      # the unfinished last block has no entry yet
                return None
            if picked is not None:
                return ("picked", 1.0) if blk in picked else None
            return ("pooled", 0.85)
        card(kind, lines, seen, pooled=shown_m,
             note="blue: exact recent tokens; brown boxes: entries" + (", filled where picked" if csa else "")
             + ("" if m <= 16 else f" (drawn 16:1, really {m}:1)"))

# ------------------------------------------------------------------ cache per token
owners = {kind: sum(1 for i in range(N_LAYERS) if PATTERN[i % len(PATTERN)] == kind and i not in SHARE) for kind in PATTERN}
total = sum(owners[kind] * cache_per_token(kind) for kind in owners)
parts = " + ".join(f"{kind} {owners[kind] * cache_per_token(kind):g}" for kind in owners if cache_per_token(kind))
y += 18
text(M, y, f"Decoding cache: {total:,.0f} B per token ({parts})", 16, "bold", "start", fit=CW)
y += 22
text(M, y, "past the short windows; KDA states, conv states and windows are a fixed size", 14, "normal", "start",
     fill=MUTED, fit=CW)
height = int(y + 26)
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" font-family="{FONT}">',
       '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
       f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{MUTED}"/></marker></defs>',
       f'<rect width="{W}" height="{height}" fill="#ffffff"/>', *out, "</svg>"]
(ROOT / "docs" / "structure.svg").write_text("\n".join(svg) + "\n")
for p in problems:
    print("warning:", p)
print(f"wrote docs/structure.svg ({W} x {height})")
