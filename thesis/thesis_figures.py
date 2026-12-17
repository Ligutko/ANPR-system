"""Figures of the thesis from thesis/thesis_numbers.json -> thesis/figures/.

Usage: python -X utf8 thesis/thesis_figures.py   (system Python with matplotlib)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
N = json.loads((HERE / "thesis_numbers.json").read_text(encoding="utf-8"))
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#4a5568"


def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(1, 26)
    ax.axis("off")
    blocks = [
        (1, "Камера\n(кадр)", "#edf2f7"),
        (21, "Детектор\nномерного знака\n(згорткова\nмережа)", "#bee3f8"),
        (41, "Розпізнавання\nсимволів\n(трансформер,\nдонавчений)", "#bee3f8"),
        (61, "Правило допуску\n(запропоноване:\nза впевненістю\nмережі)", "#fbd38d"),
        (81, "Сигнал\n«дозволено /\nвідмовлено»", "#edf2f7"),
    ]
    for x, text, color in blocks:
        ax.add_patch(FancyBboxPatch((x, 9), 17, 15, boxstyle="round,pad=0.4", fc=color, ec=GREY, lw=1))
        ax.text(x + 8.5, 16.5, text, ha="center", va="center", fontsize=9)
    for x in (18.6, 38.6, 58.6, 78.6):
        ax.add_patch(FancyArrowPatch((x, 16.5), (x + 2.2, 16.5), arrowstyle="-|>", mutation_scale=12, color=GREY))
    notes = [(29.5, "рамка номера"), (49.5, "текст і впевненість\nкожного символу"), (69.5, "список дозволених")]
    for x, t in notes:
        ax.text(x, 4.2, t, ha="center", va="center", fontsize=9, color=GREY, style="italic")
    fig.savefig(OUT / "fig1_system.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig2():
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for key, label, color in (("threshold", "поріг впевненості символу", ORANGE),
                              ("logistic", "навчена логістична модель", BLUE)):
        xs, ys = zip(*[(100 * a, 100 * b) for a, b in N["curves"][key] if a > 0])
        ax.plot(xs, ys, color=color, lw=1.8, label=label)
    row = next(r for r in N["table2"] if r["budget"] == 5)
    ax.plot([row["log_leak"]], [row["log_own"]], "o", color=BLUE)
    ax.annotate(f"{row['log_own']:.1f} % при {row['log_leak']:.1f} %".replace(".", ","),
                (row["log_leak"], row["log_own"]), (row["log_leak"] * 2.2, row["log_own"] - 14),
                arrowprops={"arrowstyle": "->", "color": GREY}, fontsize=10)
    ax.plot([100], [100], "s", color=GREY)
    ax.annotate("звичайний допуск\n(100 % / 100 %)", (100, 100), (22, 62),
                arrowprops={"arrowstyle": "->", "color": GREY}, fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 130)
    ax.set_ylim(0, 103)
    ax.set_xlabel("Пропущено сторонніх номерів, що відрізняються на один символ, %")
    ax.set_ylabel("Пропущено своїх номерів\nз однією помилкою читання, %")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower right", fontsize=10)
    fig.savefig(OUT / "fig2_rule.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig3():
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    parts = [("exact", "розпізнано точно", BLUE), ("by_rule", "визнано правилом допуску", ORANGE),
             ("not_admitted", "знайдено, але не пропущено", "#cbd5e0"), ("lost_detector", "номер не знайдено детектором", "#4a5568")]
    groups = [("x1", "як на фото"), ("x2", "удвічі далі"), ("x3", "утричі далі")]
    xs, ticks = [], []
    for g, (key, label) in enumerate(groups):
        for d, (det, short) in enumerate((("yolo-v9-t-384", "384"), ("yolo-v9-t-640", "640"))):
            x = g * 2.6 + d * 1.05
            bottom = 0
            row = N["system"][det][key]
            for name, lab, color in parts:
                v = 100 * row["parts"][name] / row["plates"]
                ax.bar(x, v, 0.95, bottom=bottom, color=color, label=lab if (g, d) == (0, 0) else None, edgecolor="white", lw=0.5)
                bottom += v
            ax.text(x, -7, short, ha="center", fontsize=9)
            ax.text(x, row["gated_pct"] / 2, f"{row['gated_pct']:.1f}".replace(".", ","), ha="center", va="center", color="white", fontsize=9)
        ticks.append((g * 2.6 + 0.525, label))
    ax.set_xticks([t_[0] for t_ in ticks], [t_[1] for t_ in ticks])
    ax.tick_params(axis="x", pad=14, length=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Свої автомобілі, %")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9, frameon=False)
    fig.savefig(OUT / "fig3_distance.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig4():
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    pts = [(v["ms_pc"], v["mean"], "CCT-XS (опублікована)" if k == "CCT-XS" else k) for k, v in N["table1"].items()]
    front = sorted([p for p in pts if not any(q[0] <= p[0] and q[1] >= p[1] and q != p for q in pts)])
    ax.plot([p[0] for p in front], [p[1] for p in front], "--", color=GREY, lw=1, label="Парето-межа опублікованих моделей")
    offsets = {"MobileViT (європейська)": (6, -12), "MobileViT (глобальна)": (-40, 9), "CCT-XS (опублікована)": (7, -4)}
    for x, y, k in pts:
        on = (x, y, k) in front
        ax.plot(x, y, "o", ms=8, color=BLUE if on else "#a0aec0")
        ax.annotate(k, (x, y), offsets.get(k, (6, 5)), textcoords="offset points", fontsize=9)
    ft = N.get("finetune")
    if ft:
        ax.plot(ft["ms_pc_ours"], ft["mean_ours"], "*", ms=15, color=ORANGE, label="донавчена модель")
        ax.annotate("CCT-XS (донавчена)", (ft["ms_pc_ours"], ft["mean_ours"]), (9, -4), textcoords="offset points", fontsize=9)
        pts.append((ft["ms_pc_ours"], ft["mean_ours"], ""))
    ax.set_xscale("log")
    ax.set_xlabel("Час обробки номерного знака на персональному комп’ютері, мс")
    ax.set_ylabel("Середня точність\nза 7 умов, %")
    ax.set_xlim(0.9, 14)
    ax.set_ylim(86.5, max(94.5, max(p[1] for p in pts) + 1.2))
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(OUT / "fig4_pareto.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    print("figures:", sorted(p.name for p in OUT.glob("*.png")))
