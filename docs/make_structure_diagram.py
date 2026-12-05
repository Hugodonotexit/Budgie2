"""Draws docs/structure.svg from config.json. Standard library only:
    python docs/make_structure_diagram.py [path/to/config.json]

Left: the layer stack (embedding, Engram injections, the blocks with their KV sharing, the head). Right: one layer, then
one card per mixer kind with a strip of what a query at the right end can read, and the decoding cache per token.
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

W = 1120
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


def box(x, y, w, h, lines, colors=PLAIN, size=12, weight="bold"):
    rect(x, y, w, h, colors)
    first = y + h / 2 - (len(lines) - 1) * (size + 3) / 2 + size * 0.35
    for i, line in enumerate(lines):
        text(x + w / 2, first + i * (size + 3), line, size, weight if i == 0 else "normal", fit=w - 10)


def arrow(x1, y1, x2, y2, col=MUTED, dash=False):
    dd = ' stroke-dasharray="5 4"' if dash else ""
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="1.5"{dd} marker-end="url(#a)"/>')


def k(n):
    if n is None:
        return "all"
    if n >= 1 << 20 and n % (1 << 20) == 0:
        return f"{n >> 20}M"
    return f"{n // 1024}k" if n >= 1024 and n % 1024 == 0 else f"{n:,}"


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


def cache_per_token(kind):
    """Bytes per token one owner layer of this kind adds (bf16), past every short window."""
    s = TYPES[kind]
    if s["mixer"] == "attention":
        return 2 * s["kv_heads"] * s["head_dim"] * 2
    if s["mixer"] in ("csa", "hca"):
        return (s["head_dim"] + (s["index_dim"] if s["mixer"] == "csa" else 0)) * 2 / s["compress"]
    return 0


# ------------------------------------------------------------------ title
text(32, 34, f"Budgie 2: {N_LAYERS} layers ({NB} blocks x {len(PATTERN)}), width {d}, {H} query heads", 19, "bold", "start")
text(32, 56, "KDA layers plus four attention kinds; every layer: x += mixer(norm(x)), x += ffn(norm(x))", 12.5,
     anchor="start", fill=MUTED)

# ------------------------------------------------------------------ left: the stack
LX, LW = 32, 530
y = 78
widths = [d // cfg["adaptive_div"] ** i for i in range(len(cfg["adaptive_cutoffs"]) + 1)]
box(LX, y, LW, 44, ["Adaptive embedding", f"{cfg['vocab_size']:,} tokens by frequency rank, clusters "
                    + "/".join(map(str, widths)) + " wide"])
y += 44
arrow(LX + 160, y, LX + 160, y + 26)
y += 26

BLOCK_X, BLOCK_W = LX, 330
row_h = 21

# block 1, expanded
rect(BLOCK_X, y, BLOCK_W, 26 + row_h * len(PATTERN) + 6, ("#ffffff", "#334155"), sw=1.8)
text(BLOCK_X + 10, y + 18, "Block 1 (owner of the shared K/V)", 12.5, "bold", "start")
ry = y + 26
row_y = {}
for pos, kind in enumerate(PATTERN):
    rect(BLOCK_X + 8, ry, BLOCK_W - 16, row_h - 3, color(kind), rx=4, sw=1.1)
    text(BLOCK_X + 16, ry + 13, summary(kind), 10.5, "normal", "start", fit=BLOCK_W - 30)
    row_y[pos] = ry + 9
    if pos in ENGRAM:
        text(BLOCK_X + BLOCK_W + 8, ry + 13, f"<- Engram read (layer {pos})", 10.5, "bold", "start", fill=ENG[1])
    ry += row_h
if ENGRAM:   # the memory vectors, computed once from the token ids, read through a gate at each injection point
    orders = cfg["engram_orders"]
    ex, ey = BLOCK_X + BLOCK_W + 30, row_y[0] + 50
    box(ex, ey, LW - BLOCK_W - 30, 62, ["Engram memory", f"{orders[0]}-{orders[-1]}-grams, {cfg['engram_heads']} hashes",
                                        f"{len(orders)} x {cfg['engram_buckets'] // 1024}k x {cfg['engram_dim']}"], ENG, 10.5)
    arrow(ex + 40, ey, ex + 40, row_y[0] + 12, col=ENG[1], dash=True)
y = ry + 6

# block 2, compact, with its sharing
shared_pos = sorted({r % len(PATTERN) for r in SHARE if r // len(PATTERN) == 1})
y += 10
rect(BLOCK_X, y, BLOCK_W, 46, ("#ffffff", "#334155"), sw=1.8)
text(BLOCK_X + 10, y + 18, "Block 2: the same ten kinds", 12.5, "bold", "start")
names = ", ".join(PATTERN[p] for p in shared_pos) or "nothing"
text(BLOCK_X + 10, y + 36, f"its {names} read block 1's K/V (own queries)", 10.5, "normal", "start", fit=BLOCK_W - 20)
for p in shared_pos:
    sx = BLOCK_X + BLOCK_W + 2
    out.append(f'<path d="M {BLOCK_X + BLOCK_W - 8} {row_y[p]} C {sx + 60} {row_y[p]}, {sx + 60} {y + 23}, {BLOCK_X + BLOCK_W} {y + 23}" '
               f'fill="none" stroke="{color(PATTERN[p])[1]}" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#a)"/>')
y += 46
rest = [i for i in ENGRAM if i >= 2 * len(PATTERN)]
y += 10
box(BLOCK_X, y, BLOCK_W, 46, [f"Blocks 3-{NB}: {NB // 2 - 1} more pairs like 1-2",
                              ("Engram also before layers " + ", ".join(map(str, rest))) if rest else "",
                              ], PLAIN, 11.5)
y += 46
arrow(LX + 160, y, LX + 160, y + 22)
y += 22
box(LX, y, LW, 40, ["RMSNorm, adaptive softmax tied to the embedding",
                    f"log-probabilities, logits soft-capped at {cfg['logit_softcap']:g}"])
stack_bottom = y + 40

# mixer legend under the stack
y = stack_bottom + 20
legend_top = y
text(LX, y, "Layers per model", 12.5, "bold", "start")
y += 8
counts = {}
for kind in PATTERN:
    counts[kind] = counts.get(kind, 0) + NB
for kind, n in counts.items():
    readers = sum(1 for r in SHARE if PATTERN[r % len(PATTERN)] == kind)
    rect(LX, y + 6, 14, 12, color(kind), rx=3, sw=1)
    extra = f" ({readers} read another layer's K/V)" if readers else ""
    text(LX + 22, y + 16, f"{kind}: {n} layers{extra}", 11, "normal", "start")
    y += 18
left_bottom = y + 10

# ------------------------------------------------------------------ right: one layer
RX, RW = 600, 488
y = 78
text(RX, y + 12, "One layer", 14, "bold", "start")
y += 22
box(RX, y, 130, 30, ["norm -> mixer"], PLAIN, 11.5)
arrow(RX + 130, y + 15, RX + 150, y + 15)
box(RX + 150, y, 36, 30, ["+"], PLAIN, 14)
arrow(RX + 186, y + 15, RX + 206, y + 15)
hid = cfg["intermediate_size"]
ffn = f"{hid[0]} x {len(hid)}" if len(set(map(str, hid))) == 1 else " > ".join(map(str, hid))
box(RX + 206, y, RW - 206, 30, [f"norm -> conv -> FFN {d}>{ffn}>{d} -> +"], FFN, 10.5)
y += 40
text(RX, y + 10, "Attention kinds: causal convs before Q and K/V, QK-norm, a sink per head.", 10.5,
     anchor="start", fill=MUTED, fit=RW)
y += 26

# ------------------------------------------------------------------ right: kind cards with a visibility strip
CELLS, CELL = 64, (RW - 20) / 64


def strip(x, yy, seen, pooled=None):
    """64 tokens, the query at the right end: seen(i) in (None, 'exact', 'pooled', 'state'); i = tokens back."""
    for c in range(CELLS):
        back = CELLS - 1 - c
        kind = seen(back)
        fill = {"exact": "#2563eb", "pooled": "#d97706", "picked": "#b45309", "state": "#16a34a",
                None: "#e2e8f0"}[kind if not isinstance(kind, tuple) else kind[0]]
        op = kind[1] if isinstance(kind, tuple) else 1.0
        out.append(f'<rect x="{x + c * CELL:.1f}" y="{yy}" width="{CELL - 1:.1f}" height="12" fill="{fill}" fill-opacity="{op:.2f}"/>')
    if pooled:
        for start in range(0, CELLS, pooled):
            out.append(f'<rect x="{x + start * CELL:.1f}" y="{yy - 1}" width="{pooled * CELL - 1:.1f}" height="14" fill="none" '
                       f'stroke="#92400e" stroke-width="0.8"/>')


def card(kind, lines, seen, pooled=None, scale_note=""):
    global y
    h = 28 + 16 * len(lines) + 24
    rect(RX, y, RW, h, color(kind))
    text(RX + 10, y + 19, kind, 13, "bold", "start")
    bpt = cache_per_token(kind)
    note = f"cache {bpt:g} B/token per owner" if bpt else "cache: fixed-size state"
    text(RX + RW - 10, y + 19, note, 10.5, "normal", "end", fill=MUTED)
    for i, line in enumerate(lines):
        text(RX + 10, y + 38 + 16 * i, line, 11, "normal", "start", fit=RW - 20)
    sy = y + 28 + 16 * len(lines) + 4
    strip(RX + 10, sy, seen, pooled)
    if scale_note:
        text(RX + RW - 10, sy + 25, scale_note, 9.5, "normal", "end", fill=MUTED)
    y += h + 8


for kind in dict.fromkeys(PATTERN):
    s = TYPES[kind]
    if s["mixer"] == "kda":
        lo, hi = cfg["kda_half_life_range"]
        card(kind, [f"{cfg['kda_heads']} heads x {cfg['kda_head_dim']}: S <- Diag(e^-lam) S + beta k (v - k^T S)^T, o = q^T S",
                    f"decay per (token, head, key channel); half-lives {k(int(lo))}-{k(int(hi))} over all KDA heads",
                    f"no positions, state restarts at <bos>; cached as {cfg['kda_state_dtype']}"],
             lambda b: ("state", max(0.12, 0.97 ** b)), scale_note="every earlier token, fading (one state per head)")
    elif s["mixer"] == "attention":
        win, dil = s["window"], s["dilation"]
        reach = None if win is None else (win - 1) * dil + 1
        scale = max(1, (reach or CELLS) // CELLS)
        ext = "stretched by rope_extension" if s["extend"] else "never stretched"
        card(kind, [f"window {k(win)} at dilation {dil}: reach {k(reach)} tokens; {s['kv_heads']} KV heads x {s['head_dim']}",
                    f"RoPE on {s['rope_dims']} of {s['head_dim']} dims ({ext})"],
             (lambda b, dil=dil, reach=reach: "exact" if b % dil == 0 and (reach is None or b < reach) else None)
             if scale == 1 else (lambda b, dil=dil: "exact" if b % dil == 0 else None),
             scale_note="" if scale == 1 else f"(one cell = one token; the pattern continues to {k(reach)})")
    else:
        m, w = s["compress"], s["window"]
        csa = s["mixer"] == "csa"
        lines = [f"{m} tokens -> one {s['head_dim']}-dim entry (key = value)"
                 + (", pooled over 2 blocks" if s["overlap"] else ""),
                 f"query: {'top ' + str(s['top_k']) + ' entries (indexer)' if csa else 'every entry'}"
                 f" + last {w} tokens + a sink",
                 f"RoPE on {s['rope_dims']} of {s['head_dim']} dims, output rotated back"]
        if csa:
            lines.append(f"indexer: {s['index_heads']} heads x {s['index_dim']}, sum_h w relu(q.k), trained by KL only")
        shown_m = m if m <= 16 else 16
        shown_w = min(w, 12)
        picked = {3, 6, 8, 11} if csa else None

        def seen(b, shown_m=shown_m, shown_w=shown_w, picked=picked):
            if b < shown_w:
                return "exact"
            blk = (CELLS - 1 - b) // shown_m
            if (blk + 1) * shown_m > CELLS - 1 + 1 - 0:          # the unfinished last block has no entry yet
                return None
            if picked is not None:
                return ("picked", 1.0) if blk in picked else None
            return ("pooled", 0.85)
        card(kind, lines, seen, pooled=shown_m,
             scale_note="blue = exact recent tokens, brown = entries" + (" (picked)" if csa else "")
             + ("" if m <= 16 else f"; drawn at 16:1, real {m}:1"))

# ------------------------------------------------------------------ bottom-left: cache per token
owners = {kind: sum(1 for i in range(N_LAYERS) if PATTERN[i % len(PATTERN)] == kind and i not in SHARE) for kind in PATTERN}
total = sum(owners[kind] * cache_per_token(kind) for kind in owners)
parts = ", ".join(f"{kind} {owners[kind] * cache_per_token(kind):g}" for kind in owners if cache_per_token(kind))
bottom = max(left_bottom, y) + 24
text(32, bottom, f"Decoding cache past the short windows: {total:,.0f} B per token ({parts}); "
     f"KDA states and windows are a fixed size.", 12, "bold", "start", fit=W - 60)

height = int(bottom + 24)
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" font-family="{FONT}">',
       '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
       f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{MUTED}"/></marker></defs>',
       f'<rect width="{W}" height="{height}" fill="#ffffff"/>', *out, "</svg>"]
(ROOT / "docs" / "structure.svg").write_text("\n".join(svg) + "\n")
for p in problems:
    print("warning:", p)
print(f"wrote docs/structure.svg ({W} x {height})")
