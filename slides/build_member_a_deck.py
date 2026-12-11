"""Build Member A's numbered slides 3, 4, and 9 from repository outputs."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "team_a" / "src"
sys.path.insert(0, str(SRC))
from config import PLAN, SIZES, n_params  # noqa: E402


OUTPUT = ROOT / "slides" / "member_a_experimental_setup.pptx"
ABLATION_FIGURE = ROOT / "team_a" / "figures" / "a7_kaplan_fixed_150m.png"
ABLATION_CSV = ROOT / "team_a" / "results" / "ablation" / "comparison.csv"
NAVY = RGBColor(25, 45, 80)
BLUE = RGBColor(39, 104, 170)
PALE = RGBColor(235, 242, 250)
GRAY = RGBColor(90, 100, 115)
WHITE = RGBColor(255, 255, 255)
GREEN = RGBColor(21, 128, 61)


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


def add_bullets(slide, x, y, w, h, items, size=15):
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
        paragraph.space_after = Pt(11)
    return box


def add_base(prs, title, number, footer):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE
    add_text(slide, 0.55, 0.25, 12.2, 0.55, title, 25, NAVY, True)
    rule = slide.shapes.add_shape(1, Inches(0.6), Inches(0.92), Inches(12.1), Inches(0.025))
    rule.fill.solid()
    rule.fill.fore_color.rgb = BLUE
    rule.line.fill.background()
    add_text(slide, 0.6, 7.12, 11.6, 0.22, footer, 9, GRAY)
    add_text(slide, 12.2, 7.08, 0.55, 0.25, f"{number:02d}", 10, BLUE, True, PP_ALIGN.RIGHT)
    return slide


def add_table(slide, rows, x, y, w, h, widths, font_size=12):
    table = slide.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for index, width in enumerate(widths):
        table.columns[index].width = Inches(width)
    for row_index, values in enumerate(rows):
        for column_index, value in enumerate(values):
            cell = table.cell(row_index, column_index)
            cell.text = str(value)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if row_index == 0 else (PALE if row_index % 2 else WHITE)
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.name = "Aptos"
                paragraph.font.size = Pt(font_size)
                paragraph.font.bold = row_index == 0
                paragraph.font.color.rgb = WHITE if row_index == 0 else NAVY
    return table


def build_deck() -> Path:
    if not ABLATION_FIGURE.is_file():
        raise FileNotFoundError(f"Missing A7 figure: {ABLATION_FIGURE}")
    with ABLATION_CSV.open(newline="", encoding="utf-8") as handle:
        comparisons = list(csv.DictReader(handle))
    if len(comparisons) != 4:
        raise ValueError(f"Expected four A7 comparisons, found {len(comparisons)}")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    slide = add_base(
        prs,
        "03 | Thiết lập thí nghiệm và quy mô",
        3,
        "Nguồn: data/prepare.py, team_a/src/config.py, team_a/figures/eda_stats.json.",
    )
    add_bullets(
        slide, 0.7, 1.35, 4.1, 4.8,
        [
            "TinyStories; tokenizer BPE byte-level, từ vựng 4.096 (EOS id 0).",
            "GPT decoder-only: RMSNorm, RoPE, causal attention, MLP GELU (4d), embedding dùng chung.",
            "Context = 256 token; batch 128 chuỗi = 32.768 token mỗi bước.",
            "Đánh giá trên 1.024 chuỗi validation cố định, không phải lấy mẫu ngẫu nhiên 1%.",
            "Năm ngân sách compute và tám kích thước mô hình tạo thành lưới 24 run.",
        ],
        15,
    )
    planned_names = {model for models in PLAN.values() for model in models}
    model_rows = [("Model", "d", "Layers", "Heads", "N_total")]
    for name, (width, layers, heads) in SIZES.items():
        if name not in planned_names:
            continue
        model_rows.append((name, width, layers, heads, f"{n_params(width, layers)[0] / 1e6:.2f}M"))
    add_table(slide, model_rows, 5.0, 1.3, 7.5, 4.9, (1.3, 1.2, 1.5, 1.3, 2.2), 12)
    add_text(
        slide, 0.8, 6.35, 11.9, 0.5,
        "EDA: tiền tố 32 token của 7.629/21.989 truyện validation (34,69%) cũng xuất hiện trong train; đây là trùng tiền tố, không chứng minh trùng toàn bộ truyện.",
        12, BLUE, True,
    )

    slide = add_base(
        prs,
        "04 | Pipeline huấn luyện và lưới 24 run",
        4,
        "Mỗi run cosine decay đến 10% learning rate cuối; số bước được làm tròn theo C, N và batch token.",
    )
    grid_rows = [("Compute C", "Các mô hình", "Run")]
    for budget, models in PLAN.items():
        grid_rows.append((f"{budget:.0e}", ", ".join(models), len(models)))
    add_table(slide, grid_rows, 0.75, 1.4, 6.2, 3.4, (1.8, 3.6, 0.8), 13)
    add_text(slide, 7.4, 1.35, 4.9, 0.4, "QUY TRÌNH", 15, BLUE, True)
    add_bullets(
        slide, 7.4, 1.8, 5.0, 3.2,
        [
            "TinyStories → BPE-4096 → luồng token train/validation.",
            "Với mỗi cặp (C, N): steps = round(C / (6N) / 32.768); D = steps × 32.768.",
            "Huấn luyện tuần tự; lưu checkpoint/resume và log JSON đã kiểm tra schema.",
            "Đánh giá trên cùng tập validation cố định và lưu đường loss train/eval.",
        ],
        14,
    )
    add_text(
        slide, 0.8, 5.15, 11.8, 0.9,
        "Thiết lập chung: AdamW (betas 0,9/0,95), LR tối đa 3e-3, warm-up 3%, gradient clip 1,0, seed 0. "
        "Cả 24/24 log đều qua kiểm tra schema và compute.",
        17, NAVY, True,
    )

    slide = add_base(
        prs,
        "09 | A7: Ablation cosine horizon cố định",
        9,
        "Horizon cố định 150M token (~4.578 bước); so sánh loss validation tại cùng số token với baseline.",
    )
    slide.shapes.add_picture(str(ABLATION_FIGURE), Inches(0.4), Inches(1.2), width=Inches(7.3))
    table_rows = [("Model", "Loss khớp", "Loss cố định", "Chênh lệch")]
    for row in comparisons:
        table_rows.append((
            row["model"],
            f"{float(row['matched_horizon_eval_loss']):.4f}",
            f"{float(row['fixed_horizon_eval_loss_at_matched_tokens']):.4f}",
            f"{float(row['fixed_minus_matched_nats']):+.4f}",
        ))
    add_table(slide, table_rows, 7.85, 1.5, 5.0, 2.6, (1.0, 1.3, 1.3, 1.4), 12)
    add_text(slide, 8.0, 4.35, 4.7, 0.45, "CẢ BỐN CHÊNH LỆCH ĐỀU ÂM", 14, GREEN, True)
    add_bullets(
        slide, 7.95, 4.8, 4.9, 1.45,
        [
            "Fixed-150M có loss validation thấp hơn ở cả bốn mốc token được ghép cặp.",
            "Kết quả không ủng hộ việc ước lượng quá cao loss ở ngân sách nhỏ.",
            "Warm-up khác nhau (137 so với 4–18 bước), nên chưa cô lập được tác động horizon.",
        ],
        13,
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(f"Created {build_deck()}")
