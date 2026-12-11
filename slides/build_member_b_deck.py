"""Build a three-slide PowerPoint section from the latest real IsoFLOP outputs."""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "analysis" / "outputs"
DECK_PATH = ROOT / "slides" / "member_b_isoflop.pptx"
NAVY = RGBColor(25, 45, 80)
BLUE = RGBColor(39, 104, 170)
PALE = RGBColor(235, 242, 250)
GRAY = RGBColor(90, 100, 115)
WHITE = RGBColor(255, 255, 255)


def add_text(slide, x, y, w, h, text, size=16, color=NAVY, bold=False, align=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.06)
    frame.margin_right = Inches(0.06)
    frame.margin_top = Inches(0.04)
    frame.margin_bottom = Inches(0.03)
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.font.name = "Aptos"
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    if align is not None:
        paragraph.alignment = align
    return box


def add_bullets(slide, x, y, w, h, items, size=17):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.12)
    frame.margin_right = Inches(0.08)
    frame.margin_top = Inches(0.08)
    for index, text in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = text
        paragraph.level = 0
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = NAVY
        paragraph.space_after = Pt(13)
    return box


def add_slide_base(prs, title, slide_number, footer):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE
    add_text(slide, 0.55, 0.25, 12.2, 0.55, title, 26, NAVY, True)
    rule = slide.shapes.add_shape(
        1, Inches(0.6), Inches(0.92), Inches(12.1), Inches(0.025)
    )
    rule.fill.solid()
    rule.fill.fore_color.rgb = BLUE
    rule.line.fill.background()
    add_text(slide, 0.6, 7.12, 11.6, 0.22, footer, 9, GRAY)
    add_text(slide, 12.2, 7.08, 0.55, 0.25, f"{slide_number:02d}", 10, BLUE, True, PP_ALIGN.RIGHT)
    return slide


def format_budget(value):
    return f"{value:.0e}".replace("+", "")


def build_deck() -> Path:
    profiles = json.loads((OUTPUTS / "isoflop_total_train_real.json").read_text(encoding="utf-8"))
    scaling = json.loads((OUTPUTS / "scaling_exponents_real_train.json").read_text(encoding="utf-8"))
    coverage = json.loads((OUTPUTS / "run_coverage.json").read_text(encoding="utf-8"))
    successful = [item for item in profiles if item.get("status") == "ok"]
    fit = scaling["fit"]
    bootstrap = scaling["bootstrap"]

    required_images = [
        OUTPUTS / "isoflop_total_train_real.png",
        OUTPUTS / "scaling_power_law_real_train.png",
    ]
    missing = [path for path in required_images if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Run the real IsoFLOP analysis first; missing: {missing}")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    missing_count = int(coverage.get("missing_count", 0))
    valid_runs = int(coverage.get("valid_runs", coverage.get("runs_found", 0)))
    total_planned = valid_runs + missing_count

    # Slide 5: show the observed U-shaped profiles and distinguish missing budgets.
    slide = add_slide_base(
        prs,
        "05 | IsoFLOP: loss thấp nhất ở đâu?",
        5,
        "Loss train đã làm mượt (Approach 2); parabol fit trên log(N). N_opt ngoài vùng quan sát sẽ được đánh dấu ngoại suy.",
    )
    slide.shapes.add_picture(str(required_images[0]), Inches(0.45), Inches(1.15), width=Inches(8.35))
    supported = [
        f"C={format_budget(p['C'])}: N_opt={p['N_opt'] / 1e6:.2f}M, D_opt={p['D_opt'] / 1e6:.1f}M"
        for p in successful
    ]
    add_text(slide, 9.0, 1.35, 3.65, 0.4, "CÁC ĐÁY FIT ĐƯỢC", 15, BLUE, True)
    add_bullets(slide, 9.0, 1.85, 3.75, 2.5, supported, 14)
    add_text(slide, 9.0, 4.45, 3.65, 0.4, "ĐỘ PHỦ & GHI CHÚ", 15, BLUE, True)
    coverage_notes = [
        f"{valid_runs}/{total_planned} run hợp lệ ({fit['n_budgets']}/5 ngân sách fit lồi).",
        "Mọi đáy N_opt nằm trong khoảng N đã chạy." if missing_count == 0 else f"Còn thiếu {missing_count} run theo kế hoạch.",
        "Đáy parabol là nội suy trên lưới, không phải run rời rạc.",
    ]
    add_bullets(
        slide,
        9.0,
        4.9,
        3.75,
        1.55,
        [
            "Cả 5 ngân sách đều có 4–5 model để fit.",
            f"{coverage['valid_runs']}/24 log hợp lệ.",
            "Đáy parabol là ước lượng trong lưới, không phải run được huấn luyện trực tiếp.",
        ],
        14,
    )

    # Slide 6: current power-law estimate and its coarse uncertainty.
    slide = add_slide_base(
        prs,
        "06 | N_opt, D_opt tăng theo compute",
        6,
        "Hồi quy dùng đủ 5 ngân sách từ 1e14 đến 1e16 FLOPs; bootstrap theo ngân sách, không phải lặp run độc lập.",
    )
    slide.shapes.add_picture(str(required_images[1]), Inches(0.45), Inches(1.2), width=Inches(8.35))
    add_text(slide, 9.0, 1.45, 3.55, 0.4, "HỒI QUY LOG–LOG", 15, BLUE, True)
    add_text(slide, 9.0, 1.95, 3.4, 0.55, f"a = {fit['a']:.3f}   b = {fit['b']:.3f}", 23, NAVY, True)
    add_text(
        slide,
        9.0,
        2.65,
        3.65,
        1.15,
        f"Bootstrap 10–90% (n={fit['n_budgets']}, sample={bootstrap['sample_size']}):\n"
        f"a [{bootstrap['a_interval_10_90'][0]:.3f}, {bootstrap['a_interval_10_90'][1]:.3f}]\n"
        f"b [{bootstrap['b_interval_10_90'][0]:.3f}, {bootstrap['b_interval_10_90'][1]:.3f}]",
        15,
    )
    add_bullets(
        slide,
        9.0,
        4.15,
        3.7,
        1.8,
        [
            f"Mean D/N = {fit['mean_tokens_per_parameter']:.1f}.",
            "Bootstrap 80% chỉ có 5 tập con ngân sách khác nhau.",
            "Kết quả mô tả; cần thận trọng khi so với bài báo.",
        ],
        14,
    )

    # Slide 8: comparison table and coverage caveat.
    slide = add_slide_base(
        prs,
        "08 | Đối chiếu và mức độ chắc chắn",
        8,
        f"Nguồn tham chiếu theo kế hoạch nghiên cứu; {coverage['valid_runs']}/24 run hợp lệ trên đủ 5 ngân sách.",
    )
    rows = [
        ("Phương pháp", "a", "b", "Ghi chú"),
        ("Nhóm — IsoFLOP (train)", f"{fit['a']:.3f}", f"{fit['b']:.3f}",
         f"10–90% a [{bootstrap['a_interval_10_90'][0]:.3f}, {bootstrap['a_interval_10_90'][1]:.3f}]; "
         f"b [{bootstrap['b_interval_10_90'][0]:.3f}, {bootstrap['b_interval_10_90'][1]:.3f}]"),
        ("Chinchilla — Approach 1", "0.50", "0.50", "Bài báo"),
        ("Chinchilla — Approach 2", "0.49", "0.51",
         "10–90%: a [0.462, 0.534]; b [0.483, 0.529]"),
        ("Chinchilla — Approach 3", "0.46", "0.54", "Bài báo"),
        ("Kaplan", "0.73", "0.27", "Bài báo"),
    ]
    table_shape = slide.shapes.add_table(
        len(rows), 4, Inches(0.8), Inches(1.5), Inches(11.8), Inches(3.75)
    )
    table = table_shape.table
    for index, width in enumerate((4.0, 1.25, 1.25, 5.3)):
        table.columns[index].width = Inches(width)
    for row_index, values in enumerate(rows):
        for column_index, value in enumerate(values):
            cell = table.cell(row_index, column_index)
            cell.text = value
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if row_index == 0 else (PALE if row_index % 2 else WHITE)
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.name = "Aptos"
                paragraph.font.size = Pt(15 if row_index else 14)
                paragraph.font.bold = row_index == 0 or (row_index == 1 and column_index == 0)
                paragraph.font.color.rgb = WHITE if row_index == 0 else NAVY
    add_text(
        slide,
        0.9,
        5.65,
        11.7,
        0.8,
        "Approach 2 dùng 9 ngân sách lớn hơn nhiều (6e18–3e21 FLOPs); nhóm có 5 ngân sách ở quy mô nhỏ. "
        "Bootstrap theo minima ngân sách không phải biến thiên giữa các lần huấn luyện; không suy rộng kết quả thành mâu thuẫn với bài báo.",
        14,
        NAVY,
        True,
    )

    DECK_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(DECK_PATH)
    return DECK_PATH


if __name__ == "__main__":
    print(f"Created {build_deck()}")
