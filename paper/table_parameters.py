"""
Table: every parameter of the model, read from config.py (and the cell-label cut-offs from cells.py),
so the table always matches the code.

    python paper/table_parameters.py
        -> figures/paper/table_parameters.md   (Markdown, to read or paste)
        -> figures/paper/table_parameters.tex  (LaTeX tabular, for the paper)
        -> figures/paper/table_parameters.png  (picture, for slides)
"""
import matplotlib.pyplot as plt

from paper_style import INK, MUTED, OUT, PAGE_WIDTH, RULE, save, setup
from config import Config
from cells import OBJECT_MIN, PLACE_MAX, SILENT_BELOW


def rows(cfg):
    """(group, symbol, value, meaning). Symbols are LaTeX; the Markdown and picture versions clean them up."""
    periods = ", ".join(str(p) for p in cfg.grid_periods)
    return [
        ("World", "L", f"{cfg.n_positions}", "positions on the ring"),
        ("World", r"\lambda", periods, "wavelengths of the location code"),
        ("World", "", f"{cfg.grid_phases}", f"phases per wavelength ({cfg.n_location_inputs} location inputs)"),
        ("World", "", f"{cfg.n_objects_per_episode} of {cfg.n_objects_total}", "objects placed per episode"),
        ("World", "", f"{cfg.object_active} of {cfg.object_inputs}", "object input lines on per object"),
        ("World", "", f"{cfg.min_object_gap}", "minimum gap between objects (positions)"),
        ("Walk", "", f"{cfg.n_episodes}", "training episodes"),
        ("Walk", "T", f"{cfg.steps_per_episode}", "steps per episode"),
        ("Walk", "", f"{cfg.keep_direction}", "chance of keeping the last move"),
        ("Memory layer", "N", f"{cfg.n_neurons}", "memory neurons"),
        ("Memory layer", "k", f"{cfg.n_winners}", "neurons that fire each step"),
        ("Slow weights W", r"\eta_W", f"{cfg.lr_slow}", "learning rate"),
        ("Slow weights W", "", f"{cfg.object_boost:g}×", "learning-rate boost while an object is in view"),
        ("Thresholds", r"\eta_\theta", f"{cfg.lr_threshold * cfg.n_neurons / cfg.n_winners:g}",
         f"learning rate ({cfg.lr_threshold:g} × N/k)"),
        ("Thresholds", r"r_{\mathrm{low}}, r_{\mathrm{high}}", f"{cfg.rate_low}, {cfg.rate_high}",
         "target band for firing rate"),
        ("Thresholds", r"\tau_r", f"{cfg.rate_window:g}", "steps averaged for the firing rate"),
        ("Thresholds", "", f"±{cfg.threshold_limit}", "threshold limit"),
        ("Fast links R", r"\eta_R", f"{cfg.lr_fast}", "learning rate (one shot)"),
        ("Fast links R", r"\gamma", f"{cfg.trace_decay}", "trace decay per step"),
        ("Decoder U", r"\eta_U", f"{cfg.lr_decoder}", "learning rate"),
        ("Decoder U", r"\delta_U", f"{cfg.decoder_decay:g}", "decay per step"),
        ("Recall", "", f"{cfg.recall_rounds}", "rounds of firing and following the links"),
        ("Recall", r"\beta", f"{cfg.link_strength:g}", "weight of the fast links during recall"),
        ("Recall", "", "2", "maximum correct recall error (positions)"),
        ("Cell labels", "", f"{SILENT_BELOW:g}", "silent: mean firing at or below this (30 episodes)"),
        ("Cell labels", "", f"< {PLACE_MAX} / > {OBJECT_MIN}",
         "W share on object inputs: place / object (mixed between)"),
    ]


def plain(symbol):
    """LaTeX symbol -> plain text for Markdown and the picture."""
    for a, b in [(r"\lambda", "λ"), (r"\eta", "η"), (r"\theta", "θ"), (r"\tau", "τ"), (r"\gamma", "γ"),
                 (r"\delta", "δ"), (r"\beta", "β"), (r"\mathrm", ""), ("$", ""), ("{", ""), ("}", "")]:
        symbol = symbol.replace(a, b)
    return symbol


def write_markdown(table, path):
    lines = ["| Part | Symbol | Value | Meaning |", "|---|---|---|---|"]
    last = None
    for group, sym, value, meaning in table:
        lines.append(f"| {group if group != last else ''} | {plain(sym)} | {plain(value)} | {meaning} |")
        last = group
    path.write_text("\n".join(lines) + "\n")


def write_latex(table, path):
    esc = lambda t: t.replace("×", r"$\times$").replace("±", r"$\pm$").replace("%", r"\%").replace("<", "$<$").replace(">", "$>$")
    out = [r"\begin{tabular}{llll}", r"\hline", r"Part & Symbol & Value & Meaning \\", r"\hline"]
    last = None
    for group, sym, value, meaning in table:
        if last is not None and group != last:
            out.append(r"\hline")
        out.append(f"{group if group != last else ''} & {('$' + sym + '$') if sym else ''} & {esc(value)} & "
                   f"{esc(meaning)} \\\\")
        last = group
    out += [r"\hline", r"\end{tabular}"]
    path.write_text("\n".join(out) + "\n")


def draw(table):
    setup()
    row_h = 0.19
    fig, ax = plt.subplots(figsize=(PAGE_WIDTH, row_h * (len(table) + 1.6)))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(len(table) + 1, -0.6)
    cols = [0.0, 0.18, 0.29, 0.53]
    for x, head in zip(cols, ["Part", "Symbol", "Value", "Meaning"]):
        ax.text(x, 0, head, fontsize=8, fontweight="bold", color=INK, va="center")
    rules = [(0.55, INK, 0.8)]
    last = None
    for i, (group, sym, value, meaning) in enumerate(table, start=1):
        if last is not None and group != last:
            rules.append((i - 0.5, RULE, 0.5))
        if group != last:
            ax.text(cols[0], i, group, fontsize=8, color=INK, va="center")
        ax.text(cols[1], i, f"${sym}$" if sym else "", fontsize=8, color=INK, va="center")
        ax.text(cols[2], i, plain(value), fontsize=8, color=INK, va="center")
        ax.text(cols[3], i, meaning, fontsize=8, color=MUTED, va="center")
        last = group
    rules.append((len(table) + 0.5, INK, 0.8))
    # rules run to the end of the longest line of text
    fig.canvas.draw()
    to_data = ax.transData.inverted()
    right = max(to_data.transform(t.get_window_extent())[1, 0] for t in ax.texts)
    for y, colour, lw in rules:
        ax.plot([0, right], [y, y], color=colour, lw=lw, clip_on=False)
    save(fig, "table_parameters.png")


def main():
    cfg = Config()
    table = rows(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    write_markdown(table, OUT / "table_parameters.md")
    write_latex(table, OUT / "table_parameters.tex")
    print(f"wrote {OUT.relative_to(OUT.parent.parent)}/table_parameters.md and .tex")
    draw(table)


if __name__ == "__main__":
    main()
