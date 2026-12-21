"""Generate publication-grade vector SVG figures directly from verified raw results.

Zero external dependencies (pure Python stdlib). Outputs crisp, web-ready SVGs into results/figures/:
  Article 1:
    - fig1_lr_diagnosis.svg     (lr=1e-5 overshoot vs lr=3e-6/1e-6: val greedy acc & KL-to-base)
    - fig2_group_size_kl.svg    (Stage A group size G in {2,4,8,16} & KL@80 vs final greedy accuracy)
    - fig3_passk_frontier.svg   (P7 unbiased pass@k, k=1..32, base vs R2_seed0)
  Article 2:
    - fig4_p1_weight_structure.svg  (P1 cross-seed cosine by layer & projection type vs random-sign control)
    - fig5_p2_transplants_1024.svg  (P2 confirmed n=1024 greedy transplants + P2-d phase-transition dose curve)
    - fig6_p5_solvability_probes.svg (P5 layer-by-layer nested-CV R^2, confound-controlled base vs R2)
"""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
ANAL = ROOT / "results" / "analysis"
INTERP = ROOT / "results" / "interp"
FIG = ROOT / "results" / "figures"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
BG = "#ffffff"
GRID = "#e5e7eb"
AXIS = "#374151"
TEXT = "#111827"
MUTED = "#6b7280"

C_BLUE = "#2563eb"
C_RED = "#dc2626"
C_GREEN = "#059669"
C_AMBER = "#d97706"
C_PURPLE = "#7c3aed"
C_SLATE = "#64748b"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_wrap(w: int, h: int, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:{BG};font-family:{FONT};">\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def load_metrics(run_dir: str):
    return [json.loads(line) for line in (RAW / run_dir / "metrics.jsonl").open()]


def polyline(pts, color, width=2.2, dash=None):
    s = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{d} points="{s}"/>'


def draw_axes(body, x0, y0, pw, ph, xticks, yticks, xlabel, ylabel, title):
    body.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 - 16:.1f}" text-anchor="middle" font-size="13.5" font-weight="600" fill="{TEXT}">{esc(title)}</text>')
    # Horizontal grid + y ticks
    for frac, lab in yticks:
        y = y0 + ph * (1.0 - frac)
        body.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        body.append(f'<text x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">{esc(lab)}</text>')
    # Vertical grid + x ticks
    for frac, lab in xticks:
        x = x0 + pw * frac
        body.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+ph}" stroke="{GRID}" stroke-width="1"/>')
        body.append(f'<text x="{x:.1f}" y="{y0 + ph + 18}" text-anchor="middle" font-size="11" fill="{MUTED}">{esc(lab)}</text>')
    # Axis lines
    body.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="{AXIS}" stroke-width="1.2"/>')
    body.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="{AXIS}" stroke-width="1.2"/>')
    body.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 + ph + 38}" text-anchor="middle" font-size="11.5" fill="{AXIS}">{esc(xlabel)}</text>')
    body.append(f'<text transform="translate({x0 - 42},{y0 + ph/2:.1f}) rotate(-90)" text-anchor="middle" font-size="11.5" fill="{AXIS}">{esc(ylabel)}</text>')


def fig1_lr_diagnosis():
    w, h = 920, 380
    body = []
    body.append(f'<text x="{w/2}" y="24" text-anchor="middle" font-size="15.5" font-weight="700" fill="{TEXT}">Figure 1: Diagnosing the lr=1e-5 Failure (fp32 Master Weights + bf16 Autocast)</text>')

    runs = [
        ("R_G8_seed0", "lr=1e-5 (seed 0, failed)", C_RED, None),
        ("R2_lr3e-6_seed0", "lr=3e-6 (seed 0, working)", C_BLUE, None),
        ("R2_lr3e-6_seed1", "lr=3e-6 (seed 1, working)", C_BLUE, "5,3"),
        ("P_lr1e-6", "lr=1e-6 (20-step pilot)", C_GREEN, None),
    ]

    # Panel A: 256-q Val Greedy Accuracy
    x0, y0, pw, ph = 70, 68, 370, 240
    xticks = [(s / 80.0, str(s)) for s in range(0, 81, 20)]
    yticks = [((v - 25) / 45.0, f"{v}%") for v in range(25, 71, 10)]
    draw_axes(body, x0, y0, pw, ph, xticks, yticks, "Training step", "Val greedy acc (n=256)", "A. Validation Greedy Accuracy")

    # Base reference line at 43.4%
    yb = y0 + ph * (1.0 - (43.36 - 25) / 45.0)
    body.append(f'<line x1="{x0}" y1="{yb:.1f}" x2="{x0+pw}" y2="{yb:.1f}" stroke="{MUTED}" stroke-width="1.1" stroke-dasharray="3,3"/>')
    body.append(f'<text x="{x0+pw-4}" y="{yb-5:.1f}" text-anchor="end" font-size="10" fill="{MUTED}">base (43.4%)</text>')

    for rdir, label, col, dash in runs:
        rows = [r for r in load_metrics(rdir) if "val_greedy_acc" in r]
        pts = [(x0 + pw * (r["step"] / 80.0), y0 + ph * (1.0 - (r["val_greedy_acc"] * 100 - 25) / 45.0)) for r in rows]
        body.append(polyline(pts, col, 2.2, dash))
        for px, py in pts:
            body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.8" fill="{col}"/>')

    # Panel B: KL to base
    x1, y1 = 520, 68
    yticks_kl = [(v / 0.6, f"{v:.1f}") for v in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]
    draw_axes(body, x1, y1, pw, ph, xticks, yticks_kl, "Training step", "KL(policy || base) [nats]", "B. Policy Drift (KL to Frozen Base)")

    for rdir, label, col, dash in runs:
        rows = [r for r in load_metrics(rdir) if "kl_to_base" in r]
        pts = [(x1 + pw * (r["step"] / 80.0), y1 + ph * (1.0 - min(0.6, r["kl_to_base"]) / 0.6)) for r in rows]
        body.append(polyline(pts, col, 2.0, dash))

    # Legend at bottom
    lx = 115
    ly = 362
    for _, label, col, dash in runs:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        body.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+22}" y2="{ly-4}" stroke="{col}" stroke-width="2.4"{d}/>')
        body.append(f'<text x="{lx+28}" y="{ly}" font-size="11" fill="{TEXT}">{esc(label)}</text>')
        lx += 190

    (FIG / "fig1_lr_diagnosis.svg").write_text(svg_wrap(w, h, body))


def fig2_group_size_kl():
    w, h = 920, 390
    body = []
    body.append(f'<text x="{w/2}" y="24" text-anchor="middle" font-size="15.5" font-weight="700" fill="{TEXT}">Group Size G (Fixed 256 Rollouts/Step) and Seed-Level KL Drift</text>')
    ef = json.loads((ANAL / "exp_f_summary.json").read_text())

    # Panel A: G in {2,4,8,16} greedy & sampled on 1024 val
    x0, y0, pw, ph = 70, 68, 370, 240
    gs = [2, 4, 8, 16]
    gx = {2: 0.12, 4: 0.37, 8: 0.63, 16: 0.88}
    xticks = [(gx[g], f"G={g}") for g in gs]
    yticks = [((v - 40) / 26.0, f"{v}%") for v in range(40, 67, 5)]
    draw_axes(body, x0, y0, pw, ph, xticks, yticks, "Group size G (256/G prompts/step)", "1024-val accuracy", "A. Accuracy by Group Size (2 Seeds)")

    # Base greedy line (45.3%)
    yb = y0 + ph * (1.0 - (45.31 - 40) / 26.0)
    body.append(f'<line x1="{x0}" y1="{yb:.1f}" x2="{x0+pw}" y2="{yb:.1f}" stroke="{MUTED}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    body.append(f'<text x="{x0+pw-4}" y="{yb-5:.1f}" text-anchor="end" font-size="10" fill="{MUTED}">base greedy (45.3%)</text>')

    g_map = {
        2: ["A_G2_s0", "A_G2_s1"],
        4: ["A_G4_s0", "A_G4_s1"],
        8: ["R2_G8_s0", "R2_G8_s1"],
        16: ["A_G16_s0", "A_G16_s1"],
    }
    mean_g_pts, mean_s_pts = [], []
    for g in gs:
        xs = x0 + pw * gx[g]
        gvals = [ef["evals"]["per_model"][k]["greedy_acc"] * 100 for k in g_map[g]]
        svals = [ef["evals"]["per_model"][k]["sample_acc"] * 100 for k in g_map[g]]
        # vertical range bar for greedy seeds
        y_lo = y0 + ph * (1.0 - (min(gvals) - 40) / 26.0)
        y_hi = y0 + ph * (1.0 - (max(gvals) - 40) / 26.0)
        body.append(f'<line x1="{xs-6:.1f}" y1="{y_lo:.1f}" x2="{xs-6:.1f}" y2="{y_hi:.1f}" stroke="{C_BLUE}" stroke-width="2" opacity="0.5"/>')
        for v in gvals:
            py = y0 + ph * (1.0 - (v - 40) / 26.0)
            body.append(f'<circle cx="{xs-6:.1f}" cy="{py:.1f}" r="4.2" fill="{C_BLUE}" opacity="0.55"/>')
        mg = sum(gvals) / 2
        ms = sum(svals) / 2
        ymg = y0 + ph * (1.0 - (mg - 40) / 26.0)
        yms = y0 + ph * (1.0 - (ms - 40) / 26.0)
        mean_g_pts.append((xs - 6, ymg))
        mean_s_pts.append((xs + 6, yms))
        body.append(f'<text x="{xs-6:.1f}" y="{min(y_hi, ymg)-8:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="{C_BLUE}">{mg:.1f}%</text>')
    body.append(polyline(mean_g_pts, C_BLUE, 2.4))
    body.append(polyline(mean_s_pts, C_AMBER, 2.0, "5,3"))
    for px, py in mean_g_pts:
        body.append(f'<rect x="{px-4:.1f}" y="{py-4:.1f}" width="8" height="8" fill="{C_BLUE}"/>')
    for px, py in mean_s_pts:
        body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="{C_AMBER}"/>')

    # Panel B: KL@80 vs 1024-val greedy accuracy across all 10 runs
    x1, y1 = 520, 68
    xticks_b = [(v / 0.6, f"{v:.1f}") for v in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]
    yticks_b = [((v - 35) / 30.0, f"{v}%") for v in range(35, 66, 5)]
    draw_axes(body, x1, y1, pw, ph, xticks_b, yticks_b, "Step-80 KL to base [nats]", "1024-val greedy accuracy", "B. KL Drift Explains Seed Variance (All 10 Runs)")

    label_meta = {
        "A_G4_s1": ("G=4 seed 1", 8, -6, "start"),
        "R2_G8_s0": ("G=8 seed 0", 8, -4, "start"),
        "A_G16_s0": ("G=16 seed 0", 8, 12, "start"),
        "A_G4_s0": ("G=4 seed 0", -8, -8, "end"),
        "R_lr1e-5_s0": ("lr=1e-5 seed 0", -8, 4, "end"),
    }
    for label, tr in ef["training"].items():
        kl = tr["kl_s80"]
        acc = ef["evals"]["per_model"][label]["greedy_acc"] * 100
        px = x1 + pw * (kl / 0.6)
        py = y1 + ph * (1.0 - (acc - 35) / 30.0)
        col = C_RED if label.startswith("R_lr1e-5") else C_GREEN
        body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.2" fill="{col}" stroke="#fff" stroke-width="1"/>')
        if label in label_meta:
            nice, dx, dy, anch = label_meta[label]
            body.append(f'<text x="{px+dx:.1f}" y="{py+dy:.1f}" text-anchor="{anch}" font-size="10" font-weight="600" fill="{col}">{nice} ({acc:.1f}%)</text>')

    # Legend
    ly = 368
    items = [
        (C_BLUE, "Greedy mean (squares) & seeds", None),
        (C_AMBER, "Sampled mean (T=1)", "5,3"),
        (C_GREEN, "lr=3e-6 runs", None),
        (C_RED, "lr=1e-5 (failed)", None),
    ]
    lx = 68
    for col, lab, dash in items:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        body.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+18}" y2="{ly-4}" stroke="{col}" stroke-width="2.4"{d}/>')
        body.append(f'<text x="{lx+24}" y="{ly}" font-size="11" fill="{TEXT}">{esc(lab)}</text>')
        lx += 210

    (FIG / "fig2_group_size_kl.svg").write_text(svg_wrap(w, h, body))


def fig3_passk_frontier():
    w, h = 680, 380
    body = []
    body.append(f'<text x="{w/2}" y="24" text-anchor="middle" font-size="15.5" font-weight="700" fill="{TEXT}">Create vs. Elicit: Unbiased pass@k Frontier (n=256 Val, K=32)</text>')
    b = json.loads((INTERP / "passk_base_n256_K32.json").read_text())
    r = json.loads((INTERP / "passk_R2_seed0_n256_K32.json").read_text())

    ks = [1, 2, 4, 8, 16, 32]
    x0, y0, pw, ph = 75, 62, 560, 245
    xticks = [(math.log2(k) / 5.0, f"k={k}") for k in ks]
    yticks = [((v - 10) / 85.0, f"{v}%") for v in range(10, 96, 15)]
    draw_axes(body, x0, y0, pw, ph, xticks, yticks, "Number of samples k (log2 scale, T=1.0)", "Unbiased pass@k accuracy", "Base OLMo-2-1B vs. GRPO (lr=3e-6, G=8, seed 0)")

    b_pts = [(x0 + pw * (math.log2(k) / 5.0), y0 + ph * (1.0 - (b["pass_at_k"][str(k)] * 100 - 10) / 85.0)) for k in ks]
    r_pts = [(x0 + pw * (math.log2(k) / 5.0), y0 + ph * (1.0 - (r["pass_at_k"][str(k)] * 100 - 10) / 85.0)) for k in ks]

    # Shaded gap between curves
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in r_pts + list(reversed(b_pts)))
    body.append(f'<polygon points="{poly}" fill="{C_BLUE}" opacity="0.10"/>')
    body.append(polyline(b_pts, C_SLATE, 2.4, "5,3"))
    body.append(polyline(r_pts, C_BLUE, 2.8))

    for k, (bx, by), (rx, ry) in zip(ks, b_pts, r_pts):
        bv = b["pass_at_k"][str(k)] * 100
        rv = r["pass_at_k"][str(k)] * 100
        body.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="4.2" fill="{C_SLATE}"/>')
        body.append(f'<circle cx="{rx:.1f}" cy="{ry:.1f}" r="4.5" fill="{C_BLUE}"/>')
        body.append(f'<text x="{bx:.1f}" y="{by+16:.1f}" text-anchor="middle" font-size="10.5" fill="{C_SLATE}">{bv:.1f}%</text>')
        body.append(f'<text x="{rx:.1f}" y="{ry-10:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="{C_BLUE}">{rv:.1f}%</text>')

    # Gap callouts at k=1 and k=32 (placed cleanly inside the shaded gap)
    body.append(f'<text x="{r_pts[0][0]+14:.1f}" y="{(r_pts[0][1]+b_pts[0][1])/2:.1f}" font-size="11" font-weight="700" fill="{C_GREEN}">+32.6 pts</text>')
    body.append(f'<text x="{r_pts[-1][0]-33:.1f}" y="{(r_pts[-1][1]+b_pts[-1][1])/2+16:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="{C_GREEN}">+11.3 pts at pass@32</text>')

    # Legend
    body.append(f'<line x1="125" y1="358" x2="151" y2="358" stroke="{C_BLUE}" stroke-width="2.8"/>')
    body.append(f'<text x="157" y="362" font-size="11.5" fill="{TEXT}">GRPO (lr=3e-6, G=8, seed 0)</text>')
    body.append(f'<line x1="385" y1="358" x2="411" y2="358" stroke="{C_SLATE}" stroke-width="2.4" stroke-dasharray="5,3"/>')
    body.append(f'<text x="417" y="362" font-size="11.5" fill="{TEXT}">Base OLMo-2-0425-1B</text>')

    (FIG / "fig3_passk_frontier.svg").write_text(svg_wrap(w, h, body))


def fig4_p1_weight_structure():
    w, h = 920, 380
    body = []
    body.append(f'<text x="{w/2}" y="24" text-anchor="middle" font-size="15.5" font-weight="700" fill="{TEXT}">Weight-Delta Geometry: Shared Cross-Seed Direction vs. Random-Sign Control</text>')
    ws = json.loads((ANAL / "weight_structure.json").read_text())

    by_layer_3 = {l: [] for l in range(16)}
    by_layer_1 = {l: [] for l in range(16)}
    projs = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    by_proj_3 = {p: [] for p in projs}
    by_proj_1 = {p: [] for p in projs}
    null_max = 0.0

    for key, val in ws.items():
        m = re.match(r"^model\.layers\.(\d+)\.(?:self_attn|mlp)\.(\w+_proj)\.weight$", key)
        if not m:
            continue
        l, p = int(m.group(1)), m.group(2)
        by_layer_3[l].append(val["lr3e-6"]["cos_seed"])
        by_layer_1[l].append(val["lr1e-5"]["cos_seed"])
        by_proj_3[p].append(val["lr3e-6"]["cos_seed"])
        by_proj_1[p].append(val["lr1e-5"]["cos_seed"])
        null_max = max(null_max, max(abs(x) for x in val["lr3e-6"]["null"]))

    # Panel A: By layer (0..15)
    x0, y0, pw, ph = 70, 68, 370, 235
    xticks = [(l / 15.0, str(l)) for l in range(0, 16, 3)]
    yticks = [(v / 0.45, f"{v:.2f}") for v in [0.0, 0.1, 0.2, 0.3, 0.4]]
    draw_axes(body, x0, y0, pw, ph, xticks, yticks, "Transformer layer", "Mean seed0-seed1 cosine", "A. Cross-Seed Weight Cosine by Depth")

    pts3 = [(x0 + pw * (l / 15.0), y0 + ph * (1.0 - (sum(by_layer_3[l]) / len(by_layer_3[l])) / 0.45)) for l in range(16)]
    pts1 = [(x0 + pw * (l / 15.0), y0 + ph * (1.0 - (sum(by_layer_1[l]) / len(by_layer_1[l])) / 0.45)) for l in range(16)]
    body.append(polyline(pts3, C_BLUE, 2.5))
    body.append(polyline(pts1, C_RED, 2.0, "5,3"))
    for px, py in pts3:
        body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{C_BLUE}"/>')
    for px, py in pts1:
        body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.8" fill="{C_RED}"/>')
    # Null control line
    yn = y0 + ph * (1.0 - null_max / 0.45)
    body.append(f'<line x1="{x0}" y1="{yn:.1f}" x2="{x0+pw}" y2="{yn:.1f}" stroke="{MUTED}" stroke-width="1.2" stroke-dasharray="3,3"/>')
    body.append(f'<text x="{x0+pw-4}" y="{yn-6:.1f}" text-anchor="end" font-size="10" fill="{MUTED}">random-sign control (|cos| &lt;= 0.005)</text>')

    # Panel B: By projection type (bar chart)
    x1, y1 = 520, 68
    xticks_p = [((i + 0.5) / len(projs), p.replace("_proj", "")) for i, p in enumerate(projs)]
    draw_axes(body, x1, y1, pw, ph, xticks_p, yticks, "Projection matrix", "Mean seed0-seed1 cosine", "B. Cross-Seed Cosine by Module Type (lr=3e-6)")
    bw = pw / len(projs) * 0.62
    for i, p in enumerate(projs):
        val = sum(by_proj_3[p]) / len(by_proj_3[p])
        bx = x1 + (i + 0.5) * (pw / len(projs)) - bw / 2
        bh = ph * (val / 0.45)
        by = y1 + ph - bh
        col = C_PURPLE if p in ("v_proj", "o_proj") else (C_BLUE if p in ("q_proj", "k_proj") else C_SLATE)
        body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.88"/>')
        body.append(f'<text x="{bx+bw/2:.1f}" y="{by-6:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="{col}">{val:.3f}</text>')

    # Legend
    body.append(f'<line x1="150" y1="358" x2="176" y2="358" stroke="{C_BLUE}" stroke-width="2.5"/>')
    body.append(f'<text x="182" y="362" font-size="11" fill="{TEXT}">lr=3e-6 (healthy R2)</text>')
    body.append(f'<line x1="330" y1="358" x2="356" y2="358" stroke="{C_RED}" stroke-width="2.0" stroke-dasharray="5,3"/>')
    body.append(f'<text x="362" y="362" font-size="11" fill="{TEXT}">lr=1e-5 (failed R)</text>')
    body.append(f'<rect x="520" y="352" width="12" height="12" rx="2" fill="{C_PURPLE}"/>')
    body.append(f'<text x="538" y="362" font-size="11" fill="{TEXT}">v_proj / o_proj (highest seed agreement)</text>')

    (FIG / "fig4_p1_weight_structure.svg").write_text(svg_wrap(w, h, body))


def fig5_p2_transplants_1024():
    w, h = 960, 440
    body = []
    body.append(f'<text x="{w/2}" y="24" text-anchor="middle" font-size="15.5" font-weight="700" fill="{TEXT}">Causal Component Transplants (n=1,024 Val) &amp; Dose Phase Transition</text>')
    p1024 = json.loads((ANAL / "p2_confirm1024_summary.json").read_text())
    p256 = json.loads((ANAL / "p2_summary.json").read_text())
    by1024 = {r["key"]: r for r in p1024["table"]}
    by256 = {r["key"]: r for r in p256["table"]}

    # Panel A: Horizontal bar chart of all 13 confirmed n=1024 conditions
    order = [
        ("A0_knock-all__layers=10-15", "knock: layers 10-15", C_GREEN),
        ("A0_add-mlp", "add: MLP (gate+up+down)", C_BLUE),
        ("A0_add-all__layers=0-4", "add: layers 0-4 only", C_GREEN),
        ("A0_add-all__alpha=0.5", "add: all @ alpha=0.5", C_PURPLE),
        ("A0_full", "A0 full (anchor)", TEXT),
        ("A0_add-attn", "add: attn (q,k,v,o) [P2-a]", C_BLUE),
        ("A0_add-all__layers=5-9", "add: layers 5-9 only", C_BLUE),
        ("A0_add-v_proj_o_proj", "add: v+o only [P2-b]", C_PURPLE),
        ("A0_knock-all__layers=0-4", "knock: layers 0-4", C_AMBER),
        ("A0_add-all__alpha=0.25", "add: all @ alpha=0.25", C_SLATE),
        ("A0_add-all__layers=10-15", "add: layers 10-15 only", C_RED),
        ("A0_add-all__random", "add: all @ random [P2-c]", C_SLATE),
        ("A0_base", "base (anchor)", MUTED),
    ]
    x0, y0, pw, ph = 185, 62, 345, 325
    body.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 - 14}" text-anchor="middle" font-size="13" font-weight="600" fill="{TEXT}">A. Greedy Accuracy (All 1024 Val Questions)</text>')
    # x-axis from 40% to 67%
    for v in range(40, 66, 5):
        x = x0 + pw * ((v - 40) / 27.0)
        body.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+ph}" stroke="{GRID}" stroke-width="1"/>')
        body.append(f'<text x="{x:.1f}" y="{y0+ph+16}" text-anchor="middle" font-size="10.5" fill="{MUTED}">{v}%</text>')
    body.append(f'<text x="{x0+pw/2:.1f}" y="{y0+ph+34}" text-anchor="middle" font-size="11.5" fill="{AXIS}">1024-val greedy accuracy (%)</text>')

    # Vertical reference lines for base and full
    xb = x0 + pw * ((by1024["A0_base"]["greedy"] * 100 - 40) / 27.0)
    xf = x0 + pw * ((by1024["A0_full"]["greedy"] * 100 - 40) / 27.0)
    body.append(f'<line x1="{xb:.1f}" y1="{y0}" x2="{xb:.1f}" y2="{y0+ph}" stroke="{MUTED}" stroke-width="1.2" stroke-dasharray="3,3"/>')
    body.append(f'<line x1="{xf:.1f}" y1="{y0}" x2="{xf:.1f}" y2="{y0+ph}" stroke="{TEXT}" stroke-width="1.2" stroke-dasharray="3,3"/>')

    row_h = ph / len(order)
    for i, (k, lab, col) in enumerate(order):
        acc = by1024[k]["greedy"] * 100
        ry = y0 + i * row_h + 4
        bh = row_h - 8
        bw = pw * max(0.0, (acc - 40) / 27.0)
        body.append(f'<text x="{x0 - 8}" y="{ry + bh/2 + 4:.1f}" text-anchor="end" font-size="11" font-weight="{"700" if k in ("A0_knock-all__layers=10-15", "A0_add-all__layers=0-4", "A0_add-all__layers=10-15") else "400"}" fill="{TEXT}">{esc(lab)}</text>')
        body.append(f'<rect x="{x0}" y="{ry:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.86"/>')
        body.append(f'<text x="{x0 + bw + 5:.1f}" y="{ry + bh/2 + 4:.1f}" font-size="10.5" font-weight="600" fill="{col}">{acc:.1f}%</text>')

    # Panel B: Dose curve (P2-d)
    x1, y1, pw2, ph2 = 605, 62, 325, 295
    alphas_256 = [(0.0, "A0_base"), (0.25, "A0_add-all__alpha=0.25"), (0.5, "A0_add-all__alpha=0.5"), (0.75, "A0_add-all__alpha=0.75"), (1.0, "A0_full"), (1.25, "A0_add-all__alpha=1.25")]
    alphas_1024 = [(0.0, "A0_base"), (0.25, "A0_add-all__alpha=0.25"), (0.5, "A0_add-all__alpha=0.5"), (1.0, "A0_full")]
    xticks_d = [(a / 1.3, f"{a:g}") for a in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]]
    yticks_d = [((v - 42) / 22.0, f"{v}%") for v in range(42, 65, 4)]
    draw_axes(body, x1, y1, pw2, ph2, xticks_d, yticks_d, "Weight-delta scale alpha (base + alpha * D)", "Greedy accuracy", "B. Dose Curve (P2-d Phase Transition)")

    pts256 = [(x1 + pw2 * (a / 1.3), y1 + ph2 * (1.0 - (by256[k]["greedy"] * 100 - 42) / 22.0)) for a, k in alphas_256]
    pts1024 = [(x1 + pw2 * (a / 1.3), y1 + ph2 * (1.0 - (by1024[k]["greedy"] * 100 - 42) / 22.0)) for a, k in alphas_1024]
    body.append(polyline(pts256, C_SLATE, 2.0, "4,3"))
    body.append(polyline(pts1024, C_PURPLE, 2.8))
    for px, py in pts256:
        body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{C_SLATE}"/>')
    for (a, k), (px, py) in zip(alphas_1024, pts1024):
        acc = by1024[k]["greedy"] * 100
        body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{C_PURPLE}" stroke="#fff" stroke-width="1"/>')
        dy = -10 if a != 0.25 else 16
        body.append(f'<text x="{px:.1f}" y="{py+dy:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_PURPLE}">{acc:.1f}%</text>')

    body.append(f'<line x1="620" y1="418" x2="644" y2="418" stroke="{C_PURPLE}" stroke-width="2.8"/>')
    body.append(f'<text x="650" y="422" font-size="11" fill="{TEXT}">Confirmed (n=1024)</text>')
    body.append(f'<line x1="785" y1="418" x2="809" y2="418" stroke="{C_SLATE}" stroke-width="2.0" stroke-dasharray="4,3"/>')
    body.append(f'<text x="815" y="422" font-size="11" fill="{TEXT}">Screen (n=256)</text>')

    (FIG / "fig5_p2_transplants_1024.svg").write_text(svg_wrap(w, h, body))


def fig6_p5_solvability_probes():
    w, h = 760, 400
    body = []
    body.append(f'<text x="{w/2}" y="24" text-anchor="middle" font-size="15.5" font-weight="700" fill="{TEXT}">Linear Solvability Probes (Last Prompt Token, 5-Fold Nested-CV Ridge)</text>')
    pb = json.loads((INTERP / "probe_base_on_basepass_n256.json").read_text())
    pr = json.loads((INTERP / "probe_R2_on_R2pass_n256.json").read_text())
    pc = json.loads((INTERP / "probe_base_on_R2pass_n256.json").read_text())

    x0, y0, pw, ph = 75, 62, 640, 255
    xticks = [(l / 16.0, str(l)) for l in range(0, 17, 2)]
    yticks = [((v + 0.05) / 0.40, f"{v:+.2f}") for v in [-0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]]
    draw_axes(body, x0, y0, pw, ph, xticks, yticks, "Residual stream layer (0 = embedding, 16 = final)", "Held-out R^2", "GRPO Preserves Solvability Signal Through Late Layers (14-16)")

    # Highlight Layers 14-16 region
    x14 = x0 + pw * (14 / 16.0)
    x16 = x0 + pw
    body.append(f'<rect x="{x14:.1f}" y="{y0}" width="{x16 - x14:.1f}" height="{ph}" fill="{C_GREEN}" opacity="0.08"/>')
    body.append(f'<text x="{(x14+x16)/2:.1f}" y="{y0+16}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_GREEN}">L14-16: +0.10 to +0.14 R^2</text>')

    def to_pts(data, key="r2"):
        return [(x0 + pw * (row["layer"] / 16.0), y0 + ph * (1.0 - (row[key] + 0.05) / 0.40)) for row in data["layers"]]

    shuf_pts = to_pts(pr, "shuf_r2_mean")
    body.append(polyline(shuf_pts, MUTED, 1.5, "3,3"))
    body.append(polyline(to_pts(pb), C_SLATE, 2.0, "5,3"))
    body.append(polyline(to_pts(pc), C_AMBER, 2.4))
    body.append(polyline(to_pts(pr), C_BLUE, 2.8))

    for pts, col in [(to_pts(pr), C_BLUE), (to_pts(pc), C_AMBER)]:
        for px, py in pts:
            body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{col}"/>')

    # Annotate Layer 10 peak and Layer 16 gap
    p10 = to_pts(pr)[10]
    body.append(f'<text x="{p10[0]:.1f}" y="{p10[1]-10:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_BLUE}">L10 peak (R^2=0.31, r=0.57)</text>')
    p16_r = to_pts(pr)[16]
    p16_c = to_pts(pc)[16]
    body.append(f'<text x="{p16_r[0]-6:.1f}" y="{p16_r[1]-8:.1f}" text-anchor="end" font-size="10.5" font-weight="700" fill="{C_BLUE}">0.207</text>')
    body.append(f'<text x="{p16_c[0]-6:.1f}" y="{p16_c[1]+15:.1f}" text-anchor="end" font-size="10.5" font-weight="700" fill="{C_AMBER}">0.069</text>')

    # Legend
    ly = 376
    items = [
        (C_BLUE, "R2 acts -> R2 pass", None),
        (C_AMBER, "base acts -> R2 pass (same target!)", None),
        (C_SLATE, "base acts -> base pass", "5,3"),
        (MUTED, "Shuffled-label control", "3,3"),
    ]
    lx = 52
    for col, lab, dash in items:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        body.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+18}" y2="{ly-4}" stroke="{col}" stroke-width="2.4"{d}/>')
        body.append(f'<text x="{lx+23}" y="{ly}" font-size="10.8" fill="{TEXT}">{esc(lab)}</text>')
        lx += 182 if "same" not in lab else 218

    (FIG / "fig6_p5_solvability_probes.svg").write_text(svg_wrap(w, h, body))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig1_lr_diagnosis()
    fig2_group_size_kl()
    fig3_passk_frontier()
    fig4_p1_weight_structure()
    fig5_p2_transplants_1024()
    fig6_p5_solvability_probes()
    print("Generated 6 SVG figures in", FIG)
    for p in sorted(FIG.glob("*.svg")):
        print(f"  {p.name:34s} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
