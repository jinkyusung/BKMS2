"""Spacious layouts: prose and math on separate lines; icons beside labels."""

BLACK, GRAY, PINK = "000000", "E8E8E8", "ECCBD9"
BLUE, GREEN, MUTED, RULE = "97D2FB", "C1DBB3", "666666", "BBBBBB"


def item(prefix, number):
    return f"{prefix.upper()}{number}"


def sequence_slide(Canvas):
    c = Canvas(3, "User Sequences and Data Preparation", "")
    c.path([(275, 172), (990, 172)], lw=1.5)
    c.text(1010, 150, "time", 22, w=100)
    for row, (user, count) in enumerate([("A", 6), ("B", 8), ("C", 10)]):
        y = 205 + 105 * row
        c.person(76, y + 2)
        c.text(138, y + 12, f"User {user}", 25, w=115)
        c.path([(254, y + 25), (275 + (count - 1) * 68 + 85, y + 25)], lw=1.5)
        for k in range(count):
            role = "train" if k < count - 2 else "val" if k == count - 2 else "test"
            c.token(275 + 68 * k, y, item(user.lower(), k + 1), role,
                    w=52, h=50, size=23)
    for row, (label, color) in enumerate([
        ("Training interactions", GRAY),
        ("Validation (second-last)", PINK),
        ("Test (last)", BLUE),
    ]):
        y = 235 + 74 * row
        c.rect(1100, y, 26, 26, color)
        c.text(1150, y - 1, label, 23, w=380)
    c.text(260, 493, "Chronological split for each user", 24, w=750, align="center")
    c.path([(72, 548), (1530, 548)], RULE, lw=1.1, arrow=False, dash=True)
    c.path([(1018, 571), (1018, 821)], RULE, lw=1.1, arrow=False, dash=True)
    c.text(222, 579, "Validation input: example length 6", 26, BLACK, True,
           w=740, align="center")
    for row, (user, history, target) in enumerate([
        ("A", ["PAD", "PAD", "A1", "A2", "A3", "A4"], "A5"),
        ("C", ["C3", "C4", "C5", "C6", "C7", "C8"], "C9"),
    ]):
        y = 641 + 83 * row
        c.text(76, y + 12, f"User {user}", 25, w=125)
        for k, token in enumerate(history):
            c.token(261 + 78 * k, y, token, "pad" if token == "PAD" else "train",
                    w=60, h=50, size=22)
        c.path([(729, y + 25), (813, y + 25)], lw=1.6)
        c.token(842, y, target, "val", w=60, h=50, size=23)
    c.text(76, 787, "first 2 removed", 18, MUTED, w=150)
    c.text(234, 802, "Pad on the left; keep the most recent items", 22,
           w=736, align="center")
    c.text(1060, 579, "Prediction context", 26, BLACK, True, w=470)
    c.text(1060, 630, "Validation", 22, w=460)
    c.text(1060, 673, "A1, A2, A3, A4", 24, w=292)
    c.path([(1360, 688), (1416, 688)], lw=1.5)
    c.token(1440, 664, "A5", "val", w=64, h=48, size=23)
    c.text(1060, 730, "Test", 22, w=460)
    c.text(1060, 773, "A1, A2, A3, A4, A5", 24, w=292)
    c.path([(1360, 788), (1416, 788)], lw=1.5)
    c.token(1440, 764, "A6", "test", w=64, h=48, size=23)
    c.footer("Example input length: 6; actual maximum length: 50. Split interactions first, then truncate and left-pad.")
    return c


def model_slide(Canvas):
    c = Canvas(4, "SASRec Architecture", "")
    c.person(94, 215)
    c.text(156, 225, "User", 26, w=140)
    c.path([(92, 315), (418, 315)], lw=1.3, arrow=False)
    for k, token in enumerate(["PAD", "PAD", "A1", "A2", "A3", "A4"]):
        c.token(92 + 56 * k, 292, token, "pad" if token == "PAD" else "train",
                w=44, h=46, size=18 if token == "PAD" else 21)
    c.text(78, 359, "Recent item history", 23, w=378, align="center")
    c.path([(161, 399), (161, 428)], lw=1.7)
    c.box(72, 435, 178, 72, "Item\nEmbedding", BLUE, BLACK, 23,
          BLACK, False, 11)
    c.box(274, 435, 178, 72, "Positional\nEmbedding", BLUE, BLACK, 23,
          BLACK, False, 11)
    c.path([(161, 509), (161, 532), (265, 532), (265, 543)], lw=1.5)
    c.path([(363, 509), (363, 532), (265, 532)], lw=1.5, arrow=False)
    c.box(72, 548, 380, 44, "Add Embeddings and Dropout", "FFFFFF", BLACK, 22)
    c.text(80, 630, "Attention mask", 24, BLACK, True, w=380)
    for i in range(6):
        for j in range(6):
            visible = i >= 2 and 2 <= j <= i
            c.rect(98 + 20 * j, 679 + 20 * i, 20, 20,
                   BLUE if visible else "FFFFFF", "777777", lw=.8)
    c.rect(261, 705, 17, 17, BLUE, "777777", lw=.9)
    c.text(296, 700, "Visible", 21, w=150)
    c.rect(261, 759, 17, 17, "FFFFFF", "777777", lw=.9)
    c.text(296, 754, "Blocked", 21, w=150)
    c.text(527, 176, "2 SASRec blocks", 27, BLACK, True, w=520, align="center")
    c.rect(527, 231, 520, 480, GRAY, BLACK, radius=20, lw=1.7)
    c.path([(454, 570), (494, 570), (494, 249), (770, 249), (770, 260)], lw=1.7)
    c.box(600, 263, 340, 44, "LayerNorm", "FFFFFF", BLACK, 24)
    c.path([(770, 309), (770, 330)], lw=1.5)
    c.box(600, 334, 340, 68, "Masked self-attention\n2 heads", BLUE, BLACK,
          24, BLACK, False, 11)
    c.path([(770, 404), (770, 432)], lw=1.5)
    c.text(811, 407, "dropout", 19, MUTED, w=125)
    c.path([(770, 249), (1010, 249), (1010, 449), (798, 449)], lw=1.5)
    c.add(770, 449, 14)
    c.path([(770, 466), (770, 482)], lw=1.5)
    c.box(600, 486, 340, 44, "LayerNorm", "FFFFFF", BLACK, 24)
    c.path([(770, 532), (770, 554)], lw=1.5)
    c.box(600, 558, 340, 68, "Feed-Forward Network\nDropout", GREEN, BLACK,
          23, BLACK, False, 11)
    c.path([(770, 628), (770, 657)], lw=1.5)
    c.path([(770, 473), (1010, 473), (1010, 674), (798, 674)], lw=1.5)
    c.add(770, 674, 14)
    c.path([(770, 691), (770, 745)], lw=1.7)
    c.box(600, 750, 340, 54, "Final LayerNorm", GRAY, BLACK, 25,
          BLACK, False, 11)
    c.path([(1100, 181), (1100, 821)], RULE, lw=1.1, arrow=False, dash=True)
    c.text(1132, 197, "User vector", 27, BLACK, True, w=400, align="center")
    c.text(1132, 248, "Last valid output", 22, w=400, align="center")
    c.vector(1236, 310, PINK, cells=8, cell_w=24, cell_h=44)
    c.text(1132, 375, "256 dimensions", 22, w=400, align="center")
    c.path([(942, 777), (1080, 777), (1080, 332), (1230, 332)], lw=1.7)
    c.path([(1332, 419), (1332, 459)], lw=1.6)
    c.box(1154, 477, 356, 64, "Inner Product", "FBD1A2", BLACK, 27,
          BLACK, True, 11)
    c.text(1132, 560, "Top-10 recommendation", 22, w=400, align="center")
    c.path([(1332, 655), (1332, 599)], lw=1.6)
    c.vector(1236, 665, GRAY, cells=8, cell_w=24, cell_h=44)
    c.text(1132, 740, "From Item Embedding", 21, w=400, align="center")
    c.text(1132, 793, "Item vector", 27, BLACK, True, w=400, align="center")
    c.footer("2 blocks, 2 heads, 256 dimensions, dropout 0.5. Input and candidate items use the same Item Embedding table.")
    return c


def training_slide(Canvas):
    c = Canvas(5, "Next-Item Prediction", "")
    c.path([(1018, 169), (1018, 723)], RULE, lw=1.1, arrow=False, dash=True)
    c.text(76, 190, "User A", 25, BLACK, True, w=150)
    c.path([(252, 199), (940, 199)], lw=1.4)
    for k in range(6):
        c.token(273 + k * 108, 175, item("a", k + 1),
                "train" if k < 4 else "val" if k == 4 else "test",
                w=64, h=48, size=23)
    c.bracket(273, 661, 242, "Training sequence", 22)
    c.text(705, 255, "Validation", 20, w=105, align="center")
    c.text(817, 255, "Test", 20, w=105, align="center")
    xs = [273 + k * 108 for k in range(6)]
    c.text(76, 361, "Input", 26, w=155)
    c.text(76, 560, "Context", 26, w=155)
    c.text(76, 675, "Target", 26, w=155)
    for k, (x, value) in enumerate(zip(xs, ["PAD", "PAD", "PAD", "A1", "A2", "A3"])):
        c.token(x, 347, value, "train" if k >= 3 else "pad", w=64, h=48, size=22)
        c.path([(x + 32, 397), (x + 32, 430)], BLACK if k >= 3 else RULE, lw=1.4)
    c.box(251, 437, 690, 60, "SASRec (causal)", GRAY, BLACK, 28,
          BLACK, True, 15)
    for k, x in enumerate(xs):
        valid = k >= 3
        c.path([(x + 32, 499), (x + 32, 541)], BLACK if valid else RULE, lw=1.4)
        if valid:
            c.vector(x, 546, PINK, cells=4, cell_w=16, cell_h=48)
        else:
            c.token(x, 546, "-", "pad", w=64, h=48, size=22)
        if valid:
            c.path([(x + 32, 596), (x + 32, 655)], lw=1.5)
        else:
            c.text(x - 7, 617, "no loss", 20, MUTED, w=78, align="center")
        c.token(x, 661, ["-", "-", "-", "A2", "A3", "A4"][k],
                "train" if valid else "pad", w=64, h=48, size=23)
    c.text(1044, 171, "One supervised position", 27, BLACK, True, w=488, align="center")
    c.text(1044, 230, "Context after A3", 23, w=488, align="center")
    c.vector(1208, 281, PINK, cells=8, cell_w=21, cell_h=40)
    c.path([(1292, 325), (1292, 345), (1157, 345), (1157, 365)], lw=1.5)
    c.path([(1292, 345), (1413, 345), (1413, 365)], lw=1.5)
    c.rect(1048, 369, 220, 94, GREEN)
    c.text(1060, 383, "Positive: A4", 23, w=196, align="center")
    c.text(1057, 422, "Next observed item", 21, w=202, align="center")
    c.rect(1290, 369, 243, 94, GRAY)
    c.text(1302, 383, "64 negatives", 23, w=219, align="center")
    c.text(1299, 422, "Unseen training items", 21, w=225, align="center")
    c.path([(1157, 465), (1157, 492), (1290, 492), (1290, 519)], lw=1.5)
    c.path([(1413, 465), (1413, 492), (1290, 492)], lw=1.5, arrow=False)
    c.box(1073, 525, 436, 58, "Softmax + cross-entropy", BLUE, BLACK,
          26, BLACK, False, 12)
    c.text(1044, 621, "Raise the next-item score", 23, w=488, align="center")
    c.text(1044, 663, "Lower sampled-negative scores", 23, w=488, align="center")
    c.path([(72, 752), (1530, 752)], RULE, lw=1.1, arrow=False, dash=True)
    c.text(76, 797, "Training loss", 25, BLACK, True, w=210)
    c.box(402, 781, 458, 58, "Next-Item Cross-Entropy", BLUE, BLACK, 24,
          BLACK, False, 10)
    c.text(887, 799, "with", 21, w=75, align="center")
    c.box(988, 781, 530, 58, "Item Embedding L2 Regularization", GRAY, BLACK,
          23, BLACK, False, 10)
    c.footer("Only non-PAD positions contribute to the loss. Negatives exclude the user's full training history.")
    return c


def make_slides(Canvas):
    return [sequence_slide(Canvas), model_slide(Canvas), training_slide(Canvas)]
