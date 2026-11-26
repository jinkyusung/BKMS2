"""Template-matched slides with separated architecture routes and ports."""

from revised_layouts import sequence_slide, training_slide

BLACK, GRAY, PINK = "000000", "E8E8E8", "ECCBD9"
BLUE, GREEN, MUTED = "97D2FB", "C1DBB3", "666666"


def model_slide(Canvas):
    c = Canvas(4, "SASRec Architecture", "")
    c.person(94, 215)
    c.text(156, 225, "User", 26, w=140)
    c.path([(92, 315), (418, 315)], lw=1.3, arrow=False)
    for k, token in enumerate(["PAD", "PAD", "A1", "A2", "A3", "A4"]):
        c.token(92 + 56 * k, 292, token, "pad" if token == "PAD" else "train",
                w=44, h=46, size=18 if token == "PAD" else 21)
    c.text(78, 359, "Recent item history", 23, w=378, align="center")
    c.path([(161, 404), (161, 428)], lw=1.5)
    c.box(72, 452, 178, 64, "Item\nEmbedding", BLUE, BLACK, 22,
          BLACK, False, 10)
    c.box(274, 452, 178, 64, "Positional\nEmbedding", BLUE, BLACK, 22,
          BLACK, False, 10)
    c.path([(161, 540), (161, 556), (265, 556), (265, 576)], lw=1.4)
    c.path([(363, 540), (363, 556), (265, 556)], lw=1.4, arrow=False)
    c.box(72, 600, 380, 46, "Add Embeddings and Dropout", "FFFFFF", BLACK, 22)
    c.text(72, 701, "Attention mask", 22, BLACK, True, w=380)
    for i in range(6):
        for j in range(6):
            visible = i >= 2 and 2 <= j <= i
            c.rect(98 + 15 * j, 745 + 15 * i, 15, 15,
                   BLUE if visible else "FFFFFF", "777777", lw=.7)
    c.rect(247, 762, 15, 15, BLUE, "777777", lw=.8)
    c.text(280, 758, "Visible", 18, w=165)
    c.rect(247, 808, 15, 15, "FFFFFF", "777777", lw=.8)
    c.text(280, 804, "Blocked", 18, w=165)

    # Preserve every architectural operation and both explicit residual paths.
    # Each vertical inter-layer gap is 48 px; arrows stop 12 px before blocks.
    c.text(530, 160, "2 SASRec blocks", 27, BLACK, True, w=560, align="center")
    c.rect(530, 210, 560, 556, GRAY, BLACK, radius=18, lw=1.5)
    c.path([(476, 623), (500, 623), (500, 265), (608, 265)], lw=1.4)
    c.box(620, 246, 350, 38, "LayerNorm", "FFFFFF", BLACK, 23)
    c.path([(795, 296), (795, 320)], lw=1.4)
    c.box(620, 332, 350, 60, "Masked Self-Attention\n2 heads", BLUE, BLACK,
          22, BLACK, False, 10)
    c.path([(795, 404), (795, 428)], lw=1.4)
    c.text(844, 404, "dropout", 18, MUTED, w=120)
    c.path([(580, 265), (580, 229), (1048, 229), (1048, 455), (837, 455)], lw=1.4)
    c.rect(577, 262, 6, 6, BLACK, None, geometry="ellipse")
    c.box(765, 440, 60, 30, "Add", "FFFFFF", BLACK, 18, BLACK, False, 6)
    c.path([(795, 482), (795, 506)], lw=1.4)
    c.path([(795, 482), (1048, 482), (1048, 727), (837, 727)], lw=1.4)
    c.rect(792, 479, 6, 6, BLACK, None, geometry="ellipse")
    c.box(620, 518, 350, 38, "LayerNorm", "FFFFFF", BLACK, 23)
    c.path([(795, 568), (795, 592)], lw=1.4)
    c.box(620, 604, 350, 60, "Feed-Forward Network\nDropout", GREEN, BLACK,
          22, BLACK, False, 10)
    c.path([(795, 676), (795, 700)], lw=1.4)
    c.box(765, 712, 60, 30, "Add", "FFFFFF", BLACK, 18, BLACK, False, 6)
    c.path([(795, 754), (795, 794)], lw=1.4)
    c.box(620, 806, 350, 40, "Final LayerNorm", "FFFFFF", BLACK, 23,
          BLACK, False, 8)

    # A separate outer lane keeps readout routing clear of both residual paths.
    c.text(1144, 195, "User Vector", 27, BLACK, True, w=390, align="center")
    c.text(1144, 250, "Last valid output", 22, w=390, align="center")
    c.vector(1236, 310, PINK, cells=8, cell_w=24, cell_h=44)
    c.path([(994, 826), (1124, 826), (1124, 332), (1212, 332)], lw=1.4)
    c.path([(1332, 378), (1332, 454)], lw=1.4)
    c.box(1154, 478, 356, 84, "Inner Product\nTop-10 Ranking", "FBD1A2", BLACK,
          25, BLACK, True, 11)
    c.path([(1332, 641), (1332, 586)], lw=1.4)
    c.vector(1236, 665, GRAY, cells=8, cell_w=24, cell_h=44)
    c.text(1144, 740, "Shared Item Embedding", 21, w=390, align="center")
    c.text(1144, 792, "Item Vector", 27, BLACK, True, w=390, align="center")
    c.footer("2 blocks, 2 heads, 256 dimensions, dropout 0.5. Input and candidate items share the Item Embedding table.")
    return c


def make_slides(Canvas):
    return [sequence_slide(Canvas), model_slide(Canvas), training_slide(Canvas)]
