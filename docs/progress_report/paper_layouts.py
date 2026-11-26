"""Paper-style diagrams following the user's architecture.pdf reference.

White ground, black outlines and arrows, semantic pastel fills, state vectors,
small mathematical labels, and dashed section dividers. Prose: Pretendard;
mathematics: compiled LaTeX, with the source exported alongside the deck.
"""

BLACK = "000000"
GRAY = "E8E8E8"
PINK = "ECCBD9"
BLUE = "97D2FB"
GREEN = "C1DBB3"
TEAL = "83C5BE"
MUTED = "666666"
RULE = "BBBBBB"


def item(prefix, number):
    return rf"${prefix}_{{{number}}}$"


def sequence_slide(Canvas):
    c = Canvas(3, "User Sequences and Data Preparation", "")

    c.path([(235, 170), (1115, 170)], lw=1.6)
    c.text(1135, 154, "time", 24)
    for row, (user, n) in enumerate([("A", 6), ("B", 8), ("C", 10)]):
        y = 213 + row * 93
        c.person(100, y - 10)
        c.text(78, y + 64, f"User {user}", 23, w=102, align="center")
        c.path([(217, y + 22), (236 + (n - 1) * 80 + 92, y + 22)], lw=1.5)
        for k in range(n):
            role = "train" if k < n - 2 else "val" if k == n - 2 else "test"
            c.token(236 + k * 80, y, item(user.lower(), k + 1), role,
                    w=58, h=45, size=27)
    for j, (label, color) in enumerate([
        ("Training interactions", GRAY),
        ("Validation: second-last", PINK),
        ("Test: last", BLUE),
    ]):
        y = 236 + 68 * j
        c.rect(1231, y, 26, 26, color)
        c.text(1272, y - 1, label, 23, w=265)
    c.text(237, 491, "(a) Chronological split for each user", 26, w=875, align="center")

    c.path([(64, 541), (1535, 541)], RULE, lw=1.2, arrow=False, dash=True)
    c.path([(1020, 564), (1020, 813)], RULE, lw=1.2, arrow=False, dash=True)

    c.text(245, 565, r"Validation input: keep the last $L=6$ items", 26,
           w=730, align="center")
    for row, (user, sequence, target) in enumerate([
        ("A", ["$0$", "$0$", "$a_1$", "$a_2$", "$a_3$", "$a_4$"], "$a_5$"),
        ("C", ["$c_3$", "$c_4$", "$c_5$", "$c_6$", "$c_7$", "$c_8$"], "$c_9$"),
    ]):
        y = 624 + row * 95
        c.text(88, y + 9, f"User {user}", 26, w=135)
        for k, token in enumerate(sequence):
            c.token(243 + k * 82, y, token, "pad" if token == "$0$" else "train",
                    w=61, h=45, size=27)
        c.path([(740, y + 22), (835, y + 22)], lw=1.7)
        c.token(858, y, target, "val", w=61, h=45, size=27)
        if user == "C":
            c.text(87, y + 45, r"$c_1,c_2$ truncated", 20, MUTED, w=160)
    c.text(227, 789, "(b) Left-padding and truncation; 0 denotes PAD", 25,
           w=750, align="center")

    c.text(1053, 569, "Prediction history (User A)", 27, BLACK, True, w=480)
    c.text(1053, 621, "Validation", 23, w=460)
    c.math(1053, 655, r"[a_1,a_2,a_3,a_4]\longrightarrow a_5", 29, w=470)
    c.text(1053, 715, "Test", 23, w=460)
    c.math(1053, 749, r"[a_1,a_2,a_3,a_4,a_5]\longrightarrow a_6", 29, w=470)
    c.footer(r"Illustrative $L=6$; actual maximum length is 50. Split interactions first; truncate and pad each input afterward.")
    return c


def model_slide(Canvas):
    c = Canvas(4, "SASRec Architecture", "")

    # Left: a compact history, input embeddings, and the actual visibility mask.
    c.person(92, 207)
    c.text(66, 284, r"User $u$", 24, w=110, align="center")
    c.path([(176, 243), (473, 243)], lw=1.4, arrow=False)
    for k, token in enumerate(["$0$", "$0$", "$a_1$", "$a_2$", "$a_3$", "$a_4$"]):
        c.token(176 + k * 51, 221, token, "pad" if token == "$0$" else "train",
                w=42, h=44, size=25)
    c.bracket(176, 473, 287, r"History $\mathcal{S}_u$", 24)
    c.path([(324, 324), (324, 364)], lw=1.8)
    c.box(118, 374, 366, 74, r"$\sqrt{d}\,\mathbf{E}[x_t]+\mathbf{P}_t$", BLUE, BLACK, 32,
          BLACK, False, 14)
    c.text(113, 467, "Item + position embeddings", 24, w=375, align="center")
    c.text(113, 502, "Dropout = 0.5", 23, w=375, align="center")

    c.text(102, 578, "Causal + padding mask", 26, BLACK, True, w=390)
    c.text(159, 616, "key position", 19, MUTED, w=190)
    for i in range(6):
        for j in range(6):
            allowed = i >= 2 and 2 <= j <= i
            c.rect(157 + j * 26, 650 + i * 26, 26, 26,
                   BLUE if allowed else "FFFFFF", "777777", lw=.9)
    c.rect(343, 677, 18, 18, BLUE, "777777", lw=1)
    c.text(374, 673, "Visible", 22, w=130)
    c.rect(343, 723, 18, 18, "FFFFFF", "777777", lw=1)
    c.text(374, 719, "Masked", 22, w=130)

    # The module silhouette and compact operation boxes follow the reference.
    c.text(590, 155, r"SASRec block $\times 2$", 29, BLACK, True, w=470, align="center")
    c.rect(567, 203, 508, 466, GRAY, BLACK, radius=23, lw=1.8)
    c.path([(484, 410), (540, 410), (540, 226), (795, 226), (795, 244)], lw=1.8)
    c.box(621, 247, 351, 42, "LayerNorm", "FFFFFF", BLACK, 25)
    c.path([(795, 290), (795, 308)], lw=1.6)
    c.box(621, 311, 351, 76, "Masked self-attention\n2 heads", BLUE, BLACK, 25,
          BLACK, False, 13)
    c.path([(795, 389), (795, 405)], lw=1.6)
    c.text(834, 385, "dropout", 20, MUTED, w=125)
    c.path([(795, 229), (1037, 229), (1037, 422), (813, 422)], lw=1.6)
    c.add(795, 422)
    c.path([(795, 440), (795, 462)], lw=1.6)
    c.box(621, 465, 351, 42, "LayerNorm", "FFFFFF", BLACK, 25)
    c.path([(795, 509), (795, 528)], lw=1.6)
    c.box(621, 531, 351, 76, "Linear → ReLU → Linear\nDropout", GREEN, BLACK,
          24, BLACK, False, 13)
    c.path([(795, 609), (795, 628)], lw=1.6)
    c.path([(795, 451), (1037, 451), (1037, 645), (813, 645)], lw=1.6)
    c.add(795, 645)
    c.path([(795, 664), (795, 717)], lw=1.8)
    c.box(621, 721, 351, 53, "Final LayerNorm", GRAY, BLACK, 27,
          BLACK, False, 11)
    c.math(636, 791, r"\mathbf{H}\in\mathbb{R}^{B\times L\times d}", 24, w=400, align="center")

    # Right: the last contextual state and a candidate vector meet at scoring.
    c.path([(1111, 163), (1111, 808)], RULE, lw=1.2, arrow=False, dash=True)
    c.text(1155, 211, r"Last valid state $\mathbf{q}_u$", 28, BLACK, True,
           w=375, align="center")
    c.vector(1236, 279, PINK, cells=8, cell_w=24, cell_h=51)
    c.text(1154, 350, "256-dim user vector", 24, w=380, align="center")
    c.path([(973, 748), (1092, 748), (1092, 304), (1231, 304)], lw=1.8)
    c.path([(1332, 389), (1332, 458)], lw=1.8)
    c.math(1148, 475, r"s(u,i)=\mathbf{q}_u^{\top}\mathbf{e}_i", 36, BLACK, w=390, align="center")
    c.text(1148, 532, "Inner-product score", 25, w=390, align="center")
    c.path([(1332, 638), (1332, 578)], lw=1.8)
    c.vector(1236, 648, GRAY, cells=8, cell_w=24, cell_h=51)
    c.text(1149, 724, r"Catalog item vector $\mathbf{e}_i$", 27, BLACK, True,
           w=390, align="center")
    c.text(1149, 765, r"from the shared item table $\mathbf{E}$", 23, w=390, align="center")
    c.footer(r"$d=256$. Non-PAD positions attend only to the past and themselves; PAD outputs are zeroed after each block.")
    return c


def training_slide(Canvas):
    c = Canvas(5, "Next-Item Prediction", "")
    c.path([(1020, 160), (1020, 807)], RULE, lw=1.2, arrow=False, dash=True)

    # A single user is used consistently with the preparation slide.
    c.text(88, 170, "User A", 26, BLACK, True, w=150)
    c.path([(263, 187), (947, 187)], lw=1.5)
    for k in range(6):
        c.token(280 + k * 113, 164, item("a", k + 1),
                "train" if k < 4 else "val" if k == 4 else "test",
                w=68, h=46, size=29)
    c.bracket(280, 687, 231, "Training sequence", 23)
    c.text(735, 241, "Valid.", 22, w=68, align="center")
    c.text(849, 241, "Test", 22, w=68, align="center")

    xs = [280 + k * 113 for k in range(6)]
    c.text(88, 349, r"Input $x_t$", 28, w=175)
    c.text(88, 572, r"State $\mathbf{h}_t$", 28, w=175)
    c.text(88, 710, r"Target $y_t$", 28, w=175)
    for k, (x, token) in enumerate(zip(xs, ["$0$", "$0$", "$0$", "$a_1$", "$a_2$", "$a_3$"])):
        valid = k >= 3
        c.token(x, 338, token, "train" if valid else "pad", w=68, h=49, size=28)
        c.path([(x + 34, 390), (x + 34, 447)], BLACK if valid else RULE, lw=1.55)

    c.box(262, 451, 685, 66, "SASRec (causal)", GRAY, BLACK, 30,
          BLACK, True, 18)
    for k, x in enumerate(xs):
        valid = k >= 3
        c.path([(x + 34, 520), (x + 34, 557)], BLACK if valid else RULE, lw=1.55)
        c.token(x, 561, ["$0$", "$0$", "$0$", r"$\mathbf{h}_1$", r"$\mathbf{h}_2$", r"$\mathbf{h}_3$"][k],
                "hidden" if valid else "pad", w=68, h=49, size=28)
        if valid:
            c.path([(x + 34, 613), (x + 34, 694)], lw=1.65)
        else:
            c.text(x - 7, 645, "no loss", 21, MUTED, w=82, align="center")
        c.token(x, 699, ["$0$", "$0$", "$0$", "$a_2$", "$a_3$", "$a_4$"][k],
                "train" if valid else "pad", w=68, h=49, size=28)
    c.text(134, 786, "(a) One-step-shifted supervision at every valid position", 26,
           w=825, align="center")

    c.text(1047, 167, "Sampled next-item objective", 28, BLACK, True,
           w=485, align="center")
    c.math(1222, 231, r"\mathbf{h}_3", 31, BLACK, w=190, align="center")
    c.vector(1222, 277, PINK, cells=8, cell_w=24, cell_h=47)
    c.path([(1318, 328), (1318, 350), (1164, 350), (1164, 384)], lw=1.6)
    c.path([(1318, 350), (1412, 350), (1412, 384)], lw=1.6)
    c.box(1060, 388, 207, 96, "Positive: $a_4$\n" + r"$s^+=\mathbf{h}_3^\top\mathbf{e}_{a_4}$", GREEN, BLACK,
          26, BLACK)
    c.box(1290, 388, 243, 96, "64 negatives\n" + r"$s_j^-=\mathbf{h}_3^\top\mathbf{e}_{n_j}$", GRAY, BLACK,
          26, BLACK)
    c.path([(1164, 487), (1164, 520), (1297, 520), (1297, 544)], lw=1.6)
    c.path([(1412, 487), (1412, 520), (1297, 520)], lw=1.6, arrow=False)
    c.box(1083, 548, 428, 62, "Softmax + cross-entropy", BLUE, BLACK,
          29, BLACK, False, 15)
    c.math(1044, 625,
           r"\ell_3=-\log\dfrac{\exp(s^+)}{\exp(s^+)+\sum_{j=1}^{64}\exp(s_j^-)}",
           30, w=488, h=84, align="center")
    c.math(1044, 715,
           r"\mathcal{L}=\dfrac{1}{|\mathcal{V}|}\sum_{t\in\mathcal{V}}\ell_t"
           r"+\dfrac{\lambda}{2}\sum_{i\in\mathcal{I}_{\mathrm{train}}}\|\mathbf{e}_i\|_2^2",
           26, w=488, h=65, align="center")
    c.text(1049, 788, "(b) One positive and 64 sampled negatives", 24,
           w=485, align="center")
    c.footer(r"Negatives exclude the user's full training history. Only positions in $\mathcal{V}$ contribute; $\lambda=10^{-6}$.")
    return c


def make_slides(Canvas):
    return [sequence_slide(Canvas), model_slide(Canvas), training_slide(Canvas)]
