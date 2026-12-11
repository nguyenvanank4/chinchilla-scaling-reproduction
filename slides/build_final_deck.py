"""Build the unified 10-slide final presentation deck (Members A + B + C)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUTS = ROOT / "analysis" / "outputs"
FIGURES = ROOT / "figures"
TEAM_A = ROOT / "team_a"
DECK_PATH = ROOT / "slides" / "final_deck_10_slides.pptx"

NAVY = RGBColor(25, 45, 80)
BLUE = RGBColor(39, 104, 170)
PALE = RGBColor(235, 242, 250)
GREEN_DARK = RGBColor(21, 128, 61)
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


def add_bullets(slide, x, y, w, h, items, size=15, space_after=9):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.10)
    frame.margin_right = Inches(0.08)
    frame.margin_top = Inches(0.05)
    for index, text in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = text
        paragraph.level = 0
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = NAVY
        paragraph.space_after = Pt(space_after)
    return box


def add_card(slide, x, y, w, h, fill_color=PALE):
    card = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    card.line.fill.background()
    return card


def add_slide_base(prs, title, slide_number, footer):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE
    add_text(slide, 0.55, 0.25, 12.2, 0.55, title, 25, NAVY, True)
    rule = slide.shapes.add_shape(
        1, Inches(0.6), Inches(0.92), Inches(12.1), Inches(0.025)
    )
    rule.fill.solid()
    rule.fill.fore_color.rgb = BLUE
    rule.line.fill.background()
    add_text(slide, 0.6, 7.12, 11.6, 0.24, footer, 9, GRAY)
    add_text(slide, 12.2, 7.08, 0.55, 0.25, f"{slide_number:02d}", 10, BLUE, True, PP_ALIGN.RIGHT)
    return slide


def style_table(table, col_widths, rows, font_size=12, header_size=12, highlight_row=None):
    for idx, width in enumerate(col_widths):
        table.columns[idx].width = Inches(width)
    for r_idx, values in enumerate(rows):
        for c_idx, val in enumerate(values):
            cell = table.cell(r_idx, c_idx)
            cell.text = str(val)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight_row is not None and r_idx == highlight_row:
                cell.fill.fore_color.rgb = RGBColor(219, 234, 254)
            else:
                cell.fill.fore_color.rgb = PALE if r_idx % 2 else WHITE
            for p in cell.text_frame.paragraphs:
                p.font.name = "Aptos"
                p.font.size = Pt(header_size if r_idx == 0 else font_size)
                p.font.bold = (r_idx == 0) or (highlight_row is not None and r_idx == highlight_row)
                p.font.color.rgb = WHITE if r_idx == 0 else NAVY


def format_budget(value: float) -> str:
    return f"{value:.0e}".replace("+", "")


def build_final_deck() -> Path:
    # Load Member A assets
    eda = json.loads((FIGURES / "eda_stats.json").read_text(encoding="utf-8"))
    with (TEAM_A / "reports" / "a4_flops_table.csv").open(encoding="utf-8") as f:
        flops_rows = list(csv.DictReader(f))
    with (TEAM_A / "reports" / "a4_throughput_table.csv").open(encoding="utf-8") as f:
        throughput_rows = {r["model"]: r for r in csv.DictReader(f)}
    with (TEAM_A / "results" / "ablation" / "comparison.csv").open(encoding="utf-8") as f:
        a7_rows = list(csv.DictReader(f))

    # Load Member B assets
    coverage = json.loads((OUTPUTS / "run_coverage.json").read_text(encoding="utf-8"))
    iso_profiles = json.loads((OUTPUTS / "isoflop_total_train_real.json").read_text(encoding="utf-8"))
    iso_scaling_train = json.loads((OUTPUTS / "scaling_exponents_real_train.json").read_text(encoding="utf-8"))
    iso_scaling_eval = json.loads((OUTPUTS / "scaling_exponents_real.json").read_text(encoding="utf-8"))

    # Load Member C assets
    paper_rep = json.loads((RESULTS / "L0_paper_replication.json").read_text(encoding="utf-8"))
    fit_params = json.loads((RESULTS / "approach3_fit_params.json").read_text(encoding="utf-8"))
    fit_nonembed_eval = json.loads((RESULTS / "approach3_fit_params_nonembed_eval.json").read_text(encoding="utf-8"))
    fit_nonembed_train = json.loads((RESULTS / "approach3_fit_params_nonembed_train.json").read_text(encoding="utf-8"))
    comparison = json.loads((RESULTS / "comparison_3_sources.json").read_text(encoding="utf-8"))
    s2_eval = comparison["source_2_isoflop"]["eval_loss"]
    s2_train = comparison["source_2_isoflop"]["train_loss"]
    s3_primary = comparison["source_3_parametric"]["primary"]
    s3_train = comparison["source_3_parametric"]["alternate_loss_type"]

    required_imgs = [
        FIGURES / "eda_length_zipf.png",
        TEAM_A / "figures" / "a7_kaplan_fixed_150m.png",
        OUTPUTS / "isoflop_total_train_real.png",
        OUTPUTS / "scaling_power_law_real_train.png",
        FIGURES / "fig_approach3_contour.png",
    ]
    missing_imgs = [p for p in required_imgs if not p.is_file()]
    if missing_imgs:
        raise FileNotFoundError(f"Missing required figures: {missing_imgs}")

    valid_runs = int(coverage["valid_runs"])
    total_planned = valid_runs + int(coverage["missing_count"])

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # ------------------------------------------------------------------
    # Slide 01 (Member C): Tiêu đề, Câu hỏi nghiên cứu & Phân công 3 mảng
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    s1.background.fill.solid()
    s1.background.fill.fore_color.rgb = WHITE
    add_card(s1, 0.0, 0.0, 13.333, 2.25, NAVY)
    add_text(
        s1, 0.7, 0.30, 11.9, 0.38,
        "HỆ THỐNG THÔNG MINH (22Nh10) — NHÓM 17 | GVHD: TS. NINH KHÁNH DUY",
        13, RGBColor(191, 219, 254), True,
    )
    add_text(
        s1, 0.7, 0.78, 11.9, 0.85,
        "Tái hiện & Kiểm chứng Chinchilla Scaling Laws\ntrên Mô hình Transformer Cỡ nhỏ (TinyStories)",
        27, WHITE, True,
    )
    add_text(
        s1, 0.7, 1.75, 11.9, 0.35,
        "Thành viên: Nguyễn Chung (Mảng A)  |  Nguyễn Thành Tài (Mảng B)  |  Nguyễn Văn An (Mảng C)",
        13, RGBColor(226, 232, 240),
    )

    add_card(s1, 0.7, 2.55, 5.7, 3.85, PALE)
    add_text(s1, 0.95, 2.75, 5.2, 0.4, "CÂU HỎI NGHIÊN CỨU TRUNG TÂM", 15, BLUE, True)
    add_bullets(
        s1, 0.95, 3.22, 5.2, 3.0,
        [
            "Với ngân sách compute cố định C ≈ 6ND, nên phân bổ số tham số N và số token D theo luật N_opt ∝ C^a, D_opt ∝ C^b như thế nào để cực tiểu hóa loss?",
            "Kaplan et al. (2020): ưu tiên tăng mô hình (a = 0.73, b = 0.27).",
            "Hoffmann et al. (2022 — Chinchilla): tăng cân bằng (a ≈ b ≈ 0.50; Approach 2: 0.49/0.51; Approach 3: 0.46/0.54).",
            "Mục tiêu: Kiểm chứng định luật ở quy mô nhỏ 0.46M–51.77M tham số trên TinyStories.",
        ],
        14.5, space_after=8,
    )

    add_card(s1, 6.7, 2.55, 5.9, 3.85, PALE)
    add_text(s1, 6.95, 2.75, 5.4, 0.4, "KIẾN TRÚC PHÂN CÔNG 3 MẢNG", 15, BLUE, True)
    add_bullets(
        s1, 6.95, 3.22, 5.4, 3.0,
        [
            "Mảng A (Chung): Chuẩn hóa TinyStories (BPE-4096), GPT (RMSNorm + RoPE), chạy lưới 24 run, benchmark A4, ablation A7 & rà soát Table A6 (A8).",
            "Mảng B (Tài): Kiểm tra độ phủ Schema 1.0, đường cong IsoFLOP Approach 2 (5 ngân sách), hồi quy log–log, Bootstrap 10–90% & Lower Envelope.",
            "Mảng C (An): Tái lập lý thuyết L0, khớp hàm tham số L̂(N, D) Approach 3 (L-BFGS-B + Huber), biến thể nonembed L3, ngoại suy C6 & Calculator C7.",
        ],
        14, space_after=9,
    )
    add_text(
        s1, 0.7, 6.62, 11.9, 0.35,
        f"Trạng thái chốt sổ: Hoàn tất {valid_runs}/{total_planned} run thực nghiệm trên 5 ngân sách (1e14, 3e14, 1e15, 3e15, 1e16 FLOPs).",
        12.5, GREEN_DARK, True,
    )
    add_text(s1, 12.2, 7.08, 0.55, 0.25, "01", 10, BLUE, True, PP_ALIGN.RIGHT)

    # ------------------------------------------------------------------
    # Slide 02 (Member C): Mức L0 Tái lập lý thuyết bài báo gốc
    # ------------------------------------------------------------------
    s2 = add_slide_base(
        prs,
        "02 | Mức L0: Tái lập Lý thuyết Bài báo Gốc (Hoffmann et al., 2022)",
        2,
        "Nguồn: results/L0_paper_replication.json & results/L0_fit_synthetic_check.json.",
    )
    eq10 = paper_rep["eq10_params"]
    cf = paper_rep["closed_form_eq4"]
    gvc = paper_rep["comparisons"]["gopher_vs_chinchilla"]
    s10x = paper_rep["comparisons"]["scaling_10x_compute"]

    add_card(s2, 0.6, 1.15, 5.85, 2.6, PALE)
    add_text(s2, 0.8, 1.3, 5.4, 0.35, "MÔ HÌNH THAM SỐ EQ. 10 & NGHIỆM ĐÓNG EQ. 4", 14, BLUE, True)
    add_bullets(
        s2, 0.8, 1.72, 5.45, 1.9,
        [
            f"L̂(N, D) = {eq10['E']} + {eq10['A']}/N^{eq10['alpha']} + {eq10['B']}/D^{eq10['beta']}",
            f"Nghiệm giải tích: a = {cf['a']:.4f}, b = {cf['b']:.4f}, G = {cf['G']:.4f}",
            "Synthetic check (24 điểm, σ=0.002): khôi phục đủ 8 tham số với sai số tối đa < 0.15%.",
        ],
        14, space_after=8,
    )

    add_card(s2, 0.6, 3.95, 5.85, 2.85, PALE)
    add_text(s2, 0.8, 4.1, 5.4, 0.35, "ĐỐI CHIẾU GOPHER vs. CHINCHILLA (C ≈ 5.76e23)", 14, BLUE, True)
    add_bullets(
        s2, 0.8, 4.52, 5.45, 2.1,
        [
            f"Gopher (280B params, 300B tokens, D/N = {gvc['gopher']['tokens_per_param']:.2f}): L̂ = {gvc['gopher']['predicted_loss']:.4f}",
            f"Chinchilla (70B params, 1.4T tokens, D/N = {gvc['chinchilla']['tokens_per_param']:.1f}): L̂ = {gvc['chinchilla']['predicted_loss']:.4f}",
            f"Chinchilla giảm loss {gvc['direct_difference']['loss_reduction_gopher_to_chinchilla']:.4f} với N nhỏ hơn 4×.",
        ],
        14, space_after=8,
    )

    add_text(s2, 6.75, 1.15, 5.95, 0.35, "HỆ SỐ NHÂN KHI TĂNG 10× COMPUTE (Table 3 & Eq. 4)", 14, BLUE, True)
    t2_rows = [
        ("Phương pháp", "a", "b", "N_opt (10× C)", "D_opt (10× C)"),
        ("Chinchilla Eq. 10", f"{s10x['chinchilla_eq10']['a']:.4f}", f"{s10x['chinchilla_eq10']['b']:.4f}",
         f"{s10x['chinchilla_eq10']['N_opt_multiplier']:.2f}×", f"{s10x['chinchilla_eq10']['D_opt_multiplier']:.2f}×"),
        ("Chinchilla (1/2, 1/2)", "0.5000", "0.5000",
         f"{s10x['chinchilla_approx_half']['N_opt_multiplier']:.2f}×", f"{s10x['chinchilla_approx_half']['D_opt_multiplier']:.2f}×"),
        ("Kaplan et al. (2020)", "0.7300", "0.2700",
         f"{s10x['kaplan_2020']['N_opt_multiplier']:.2f}×", f"{s10x['kaplan_2020']['D_opt_multiplier']:.2f}×"),
    ]
    t2 = s2.shapes.add_table(len(t2_rows), 5, Inches(6.75), Inches(1.6), Inches(5.95), Inches(2.55)).table
    style_table(t2, (2.25, 0.85, 0.85, 1.0, 1.0), t2_rows, font_size=12, header_size=12, highlight_row=1)

    add_card(s2, 6.75, 4.4, 5.95, 2.4, PALE)
    add_text(s2, 6.95, 4.55, 5.5, 0.35, "Ý NGHĨA TÁI LẬP L0", 14, BLUE, True)
    add_bullets(
        s2, 6.95, 4.95, 5.55, 1.7,
        [
            "Xác nhận pipeline toán học (Eq. 4, Eq. 10, L-BFGS-B + Huber) hoạt động chính xác trước khi đưa dữ liệu TinyStories vào.",
            "Cung cấp chuẩn đối chiếu trực tiếp cho Approach 2 (Mảng B) và Approach 3 (Mảng C).",
        ],
        13.5, space_after=8,
    )

    # ------------------------------------------------------------------
    # Slide 03 (Member A): Dữ liệu TinyStories, BPE-4096 & EDA Zipf
    # ------------------------------------------------------------------
    s3 = add_slide_base(
        prs,
        "03 | Dữ liệu TinyStories, Tokenizer BPE-4096 & EDA (A1)",
        3,
        "Nguồn: figures/eda_stats.json & figures/eda_length_zipf.png (ctx_len=256, batch_tokens=32,768).",
    )
    s3.shapes.add_picture(str(FIGURES / "eda_length_zipf.png"), Inches(0.45), Inches(1.2), width=Inches(7.6))

    add_card(s3, 8.25, 1.15, 4.5, 2.7, PALE)
    add_text(s3, 8.45, 1.3, 4.1, 0.35, "QUY MÔ & PHÂN BỐ ĐỘ DÀI", 14, BLUE, True)
    add_bullets(
        s3, 8.45, 1.7, 4.1, 2.0,
        [
            f"Train: {eda['train']['n_tokens']/1e6:.2f}M tokens ({eda['train']['n_stories']/1e6:.2f}M truyện).",
            f"Validation: {eda['val']['n_tokens']/1e6:.2f}M tokens ({eda['val']['n_stories']:,} truyện; eval cố định 1,024 chuỗi).",
            f"Độ dài TB {eda['train']['tokens_per_story']['mean']:.1f} tok/truyện; {eda['train']['pct_stories_longer_than_ctx']:.2f}% dài hơn ctx=256.",
            f"Hiệu suất nén BPE-4096: {eda['compression']['chars_per_token']:.2f} ký tự/token.",
        ],
        13.5, space_after=6,
    )

    add_card(s3, 8.25, 4.05, 4.5, 2.75, PALE)
    add_text(s3, 8.45, 4.2, 4.1, 0.35, "ZIPF & PHÁT HIỆN TRÙNG LẶP", 14, BLUE, True)
    add_bullets(
        s3, 8.45, 4.6, 4.1, 2.05,
        [
            f"Vocab sử dụng: {eda['token_usage']['vocab_used']}/{eda['token_usage']['vocab_size']}; top-100 token chiếm {eda['token_usage']['top100_share_pct']:.2f}%.",
            f"Trùng lặp prefix 32-token train/val: {eda['leakage']['pct']:.2f}% ({eda['leakage']['val_stories_prefix_in_train']:,}/{eda['leakage']['val_stories_checked']:,}).",
            f"Trùng prefix nội bộ train: {eda['leakage']['duplicate_prefixes_inside_train_pct']:.2f}%.",
            "C1e16_S4 (484.4M tok) chạm ~0.997 epoch → giới hạn tự nhiên ở 1e16.",
        ],
        13.5, space_after=6,
    )

    # ------------------------------------------------------------------
    # Slide 04 (Member A): Kiến trúc GPT, Lưới S1–S8 & Benchmark A4
    # ------------------------------------------------------------------
    s4 = add_slide_base(
        prs,
        "04 | Kiến trúc GPT, Lưới Thực nghiệm S1–S8 & Benchmark A4",
        4,
        "Nguồn: team_a/src/config.py, team_a/reports/a4_flops_table.csv, a4_throughput_table.csv (RTX 3050 bf16).",
    )
    add_card(s4, 0.6, 1.15, 12.1, 1.18, PALE)
    add_text(s4, 0.85, 1.25, 11.6, 0.32, "KIẾN TRÚC & THIẾT LẬP HUẤN LUYỆN CHUẨN CHINCHILLA (A2–A3)", 13.5, BLUE, True)
    add_text(
        s4, 0.85, 1.62, 11.6, 0.6,
        "Decoder-only GPT: RMSNorm, RoPE, Causal Self-Attention, MLP 4d, Tied Embeddings (vocab=4096, ctx=256) | "
        "AdamW (β1=0.9, β2=0.95, wd=0.1, grad_clip=1.0), Matched Cosine LR (lr_max=3e-3 → 0.1×lr_max), batch=32,768 tok/step.",
        13, NAVY,
    )

    t4_rows = [("Mô hình", "d / L / H", "N_total", "N_nonembed", "Emb (%)", "App. F / 6ND", "Throughput (tok/s)")]
    for r in flops_rows:
        m = r["model"]
        n_tot = int(r["N_total"])
        d_m = int(r["d_model"])
        l_m = int(r["layers"])
        n_ne = 12 * l_m * d_m * d_m
        emb_pct = (n_tot - n_ne) / n_tot * 100.0
        tp = throughput_rows[m]
        t4_rows.append((
            m,
            f"{d_m} / {l_m} / {r['heads']}",
            f"{n_tot:,}",
            f"{n_ne:,}",
            f"{emb_pct:.1f}%",
            f"{float(r['appendix_f_over_6ND']):.2f}×",
            f"{int(tp['tokens_per_second']):,}",
        ))
    t4 = s4.shapes.add_table(len(t4_rows), 7, Inches(0.6), Inches(2.5), Inches(12.1), Inches(3.5)).table
    style_table(t4, (1.1, 1.7, 1.85, 1.85, 1.3, 1.75, 2.55), t4_rows, font_size=12, header_size=12)

    add_text(
        s4, 0.6, 6.22, 12.1, 0.68,
        "Nhận xét A4: Embedding chiếm 57.1% ở S1 (458K) nhưng chỉ còn 5.1% ở S8 (51.8M); FLOPs Appendix F cao hơn 6ND từ 1.86× (S1) giảm về 1.11× (S8). "
        "Lưới PLAN gồm 24 run trên 5 ngân sách 1e14, 3e14, 1e15, 3e15, 1e16 FLOPs (bảo đảm sai số 6ND < 5%).",
        13, NAVY, True,
    )

    # ------------------------------------------------------------------
    # Slide 05 (Member B): IsoFLOP Profiles trên đủ 24/24 Run
    # ------------------------------------------------------------------
    s5 = add_slide_base(
        prs,
        "05 | Approach 2 (IsoFLOP): Loss thấp nhất ở đâu? (24/24 Run)",
        5,
        "Loss train đã làm mượt Gaussian (Approach 2); parabol fit trên ln(N). Nguồn: analysis/outputs/isoflop_total_train_real.json.",
    )
    s5.shapes.add_picture(str(OUTPUTS / "isoflop_total_train_real.png"), Inches(0.45), Inches(1.15), width=Inches(8.25))
    successful = [p for p in iso_profiles if p.get("status") == "ok"]
    add_text(s5, 8.95, 1.3, 3.8, 0.4, "5/5 ĐÁY FIT LỒI ĐƯỢC", 15, BLUE, True)
    supported = [
        f"C={format_budget(p['C'])}: N_opt={p['N_opt']/1e6:.2f}M, D_opt={p['D_opt']/1e6:.1f}M (L={p['predicted_loss']:.3f})"
        for p in successful
    ]
    add_bullets(s5, 8.95, 1.78, 3.85, 2.8, supported, 13.5, space_after=8)
    add_card(s5, 8.95, 4.75, 3.85, 2.0, PALE)
    add_text(s5, 9.15, 4.9, 3.45, 0.35, "ĐỘ PHỦ & TÍNH HỢP LỆ", 14, BLUE, True)
    add_bullets(
        s5, 9.15, 5.3, 3.45, 1.35,
        [
            f"{valid_runs}/{total_planned} run đạt chuẩn Schema 1.0 & 6ND.",
            "Cả 5/5 ngân sách có đáy nằm hoàn toàn trong khoảng N đã chạy.",
        ],
        13.5, space_after=6,
    )

    # ------------------------------------------------------------------
    # Slide 06 (Member B): Power-Law Regression & Bootstrap 10–90%
    # ------------------------------------------------------------------
    fit_b = iso_scaling_train["fit"]
    boot_b = iso_scaling_train["bootstrap"]
    fit_b_ev = iso_scaling_eval["fit"]
    s6 = add_slide_base(
        prs,
        "06 | Approach 2: Hồi quy Power-Law N_opt, D_opt theo Compute C",
        6,
        f"Hồi quy log–log trên {fit_b['n_budgets']} ngân sách (24/24 run); R²_N={fit_b['N_R2']:.4f}, R²_D={fit_b['D_R2']:.4f}.",
    )
    s6.shapes.add_picture(str(OUTPUTS / "scaling_power_law_real_train.png"), Inches(0.45), Inches(1.18), width=Inches(8.25))
    add_text(s6, 8.95, 1.35, 3.8, 0.4, "HỒI QUY LOG–LOG (TRAIN)", 15, BLUE, True)
    add_text(s6, 8.95, 1.82, 3.8, 0.5, f"a = {fit_b['a']:.4f}   b = {fit_b['b']:.4f}", 22, NAVY, True)
    add_card(s6, 8.95, 2.48, 3.85, 1.7, PALE)
    add_text(
        s6, 9.15, 2.6, 3.5, 1.45,
        f"Bootstrap 10–90% (n={fit_b['n_budgets']}, sample={boot_b['sample_size']}):\n"
        f"• a ∈ [{boot_b['a_interval_10_90'][0]:.4f}, {boot_b['a_interval_10_90'][1]:.4f}]\n"
        f"• b ∈ [{boot_b['b_interval_10_90'][0]:.4f}, {boot_b['b_interval_10_90'][1]:.4f}]",
        14, NAVY,
    )
    p16_train = next(p for p in successful if abs(float(p["C"]) - 1e16) / 1e16 < 1e-6)
    d_over_n_1e16_train = float(p16_train["D_opt"]) / float(p16_train["N_opt"])
    add_bullets(
        s6, 8.95, 4.35, 3.85, 2.4,
        [
            f"R²_N = {fit_b['N_R2']:.4f}, R²_D = {fit_b['D_R2']:.4f}.",
            f"Mean D/N = {fit_b['mean_tokens_per_parameter']:.1f} (tại 1e16: ~{d_over_n_1e16_train:.1f}).",
            f"Kiểm tra nhạy cảm eval loss: a = {fit_b_ev['a']:.4f}, b = {fit_b_ev['b']:.4f} (gần như trùng khớp).",
            "Đủ 5 ngân sách giúp khoảng tin cậy thu hẹp mạnh so với bản 3 ngân sách.",
        ],
        13.5, space_after=7,
    )

    # ------------------------------------------------------------------
    # Slide 07 (Member C): Approach 3 Contour, Nonembed L3 & Ngoại suy C6
    # ------------------------------------------------------------------
    extrap = comparison["extrapolation_c1e16"]
    acmp = extrap["allocation_comparison"]
    heval = extrap["holdout_loss_evaluation"]
    s7 = add_slide_base(
        prs,
        "07 | Approach 3: Đường đồng mức, Nonembed (L3) & Ngoại suy (C5, C6)",
        7,
        "Nguồn: results/approach3_fit_params*.json, results/comparison_3_sources.json, figures/fig_approach3_contour.png.",
    )
    s7.shapes.add_picture(str(FIGURES / "fig_approach3_contour.png"), Inches(0.45), Inches(1.12), width=Inches(7.35))

    add_card(s7, 8.0, 1.12, 4.8, 2.75, PALE)
    add_text(s7, 8.2, 1.24, 4.45, 0.35, "KHỚP HÀM 24/24 RUN (TOTAL vs. NONEMBED)", 13.5, BLUE, True)
    add_bullets(
        s7, 8.2, 1.60, 4.45, 2.2,
        [
            f"Total (eval): E={fit_params['E']:.4f}, α={fit_params['alpha']:.4f}, β={fit_params['beta']:.4f} → a={fit_params['a']:.4f}, b={fit_params['b']:.4f} (R²={fit_params['fit_quality']['r2']:.4f})",
            f"Nonembed (eval): α={fit_nonembed_eval['alpha']:.4f}, β={fit_nonembed_eval['beta']:.4f} → a={fit_nonembed_eval['a']:.4f}, b={fit_nonembed_eval['b']:.4f}",
            f"Nonembed (train): α={fit_nonembed_train['alpha']:.4f} → a={fit_nonembed_train['a']:.4f}, R²={fit_nonembed_train['fit_quality']['r2']:.4f}",
        ],
        12.5, space_after=5,
    )

    add_text(s7, 8.0, 3.95, 4.8, 0.35, "NGOẠI SUY C < 1e16 → C = 1e16 (C6)", 14, BLUE, True)
    t7_rows = [
        ("Đại lượng", f"Extrap ({extrap['num_train_points']})", f"Full ({valid_runs})", "Sai số"),
        ("N_opt", f"{acmp['N_opt']['extrapolated']/1e6:.2f}M", f"{acmp['N_opt']['full_fit']/1e6:.2f}M",
         f"{acmp['N_opt']['signed_pct_error']:+.2f}%"),
        ("D_opt", f"{acmp['D_opt']['extrapolated']/1e6:.1f}M", f"{acmp['D_opt']['full_fit']/1e6:.1f}M",
         f"{acmp['D_opt']['signed_pct_error']:+.2f}%"),
        ("Loss L̂", f"{acmp['predicted_loss']['extrapolated']:.4f}", f"{acmp['predicted_loss']['full_fit']:.4f}",
         f"{acmp['predicted_loss']['signed_pct_error']:+.2f}%"),
    ]
    t7 = s7.shapes.add_table(len(t7_rows), 4, Inches(8.0), Inches(4.32), Inches(4.8), Inches(1.85)).table
    style_table(t7, (1.15, 1.25, 1.25, 1.15), t7_rows, font_size=12, header_size=12, highlight_row=1)

    add_text(
        s7, 8.0, 6.25, 4.8, 0.72,
        f"Holdout C=1e16 ({extrap['num_holdout_points']} run): RMSE={heval['holdout_rmse_extrap']:.4f}, MAPE={heval['holdout_mape_extrap_pct']:.2f}%.\n"
        f"Trừ embedding khiến α giảm về ~{fit_nonembed_eval['alpha']:.3f} (gần Chinchilla 0.34), lý giải độ lệch của a.",
        11.5, GREEN_DARK, True,
    )

    # ------------------------------------------------------------------
    # Slide 08 (Member B): Đối chiếu IsoFLOP & Mức độ chắc chắn
    # ------------------------------------------------------------------
    s8 = add_slide_base(
        prs,
        "08 | Đối chiếu IsoFLOP với Chinchilla / Kaplan & Độ tin cậy",
        8,
        f"Độ phủ hoàn chỉnh {valid_runs}/{total_planned} run trên 5 ngân sách (analysis/outputs/scaling_exponents_real_train.csv).",
    )
    t8_rows = [
        ("Phương pháp", "a", "b", "Khoảng 10–90% / Ghi chú"),
        ("Nhóm — IsoFLOP (train, 24 run)", f"{fit_b['a']:.4f}", f"{fit_b['b']:.4f}",
         f"a [{boot_b['a_interval_10_90'][0]:.3f}, {boot_b['a_interval_10_90'][1]:.3f}]; b [{boot_b['b_interval_10_90'][0]:.3f}, {boot_b['b_interval_10_90'][1]:.3f}]"),
        ("Nhóm — IsoFLOP (eval, 24 run)", f"{fit_b_ev['a']:.4f}", f"{fit_b_ev['b']:.4f}",
         f"a [{iso_scaling_eval['bootstrap']['a_interval_10_90'][0]:.3f}, {iso_scaling_eval['bootstrap']['a_interval_10_90'][1]:.3f}]; R²_N={fit_b_ev['N_R2']:.4f}"),
        ("Chinchilla — Approach 1", "0.5000", "0.5000", "Hoffmann et al. (2022)"),
        ("Chinchilla — Approach 2", "0.4900", "0.5100", "10–90%: a [0.462, 0.534]; b [0.483, 0.529] (9 ngân sách 6e18–3e21)"),
        ("Chinchilla — Approach 3", "0.4600", "0.5400", "Hoffmann et al. (2022) — Table A3"),
        ("Kaplan et al. (2020)", "0.7300", "0.2700", "Fixed-horizon baseline"),
    ]
    t8 = s8.shapes.add_table(len(t8_rows), 4, Inches(0.6), Inches(1.25), Inches(12.1), Inches(4.0)).table
    style_table(t8, (3.7, 1.15, 1.15, 6.1), t8_rows, font_size=13, header_size=13, highlight_row=1)
    add_card(s8, 0.6, 5.45, 12.1, 1.35, PALE)
    iso_dn_min = min(s2_train["tokens_per_param_at_1e16"], s2_eval["tokens_per_param_at_1e16"])
    iso_dn_max = max(s2_train["tokens_per_param_at_1e16"], s2_eval["tokens_per_param_at_1e16"])
    add_text(
        s8, 0.85, 5.62, 11.6, 1.05,
        f"Nhận định: Với đủ 5 ngân sách (1e14–1e16), khoảng bootstrap 10–90% của IsoFLOP "
        f"[{boot_b['a_interval_10_90'][0]:.3f}, {boot_b['a_interval_10_90'][1]:.3f}] thu hẹp rõ rệt, nằm hoàn toàn giữa Chinchilla (0.49) và Kaplan (0.73). "
        f"Tại C=1e16, IsoFLOP đề xuất D/N ≈ {iso_dn_min:.1f}–{iso_dn_max:.1f} tokens/param, tiệm cận quy tắc ~20 của Chinchilla; phần sai khác số mũ chủ yếu đến từ quy mô nhỏ (embedding 5–57%) và TinyStories.",
        13.5, NAVY, True,
    )

    # ------------------------------------------------------------------
    # Slide 09 (Member A): Ablation A7 & Đọc phê phán Table A6 (A8)
    # ------------------------------------------------------------------
    s9 = add_slide_base(
        prs,
        "09 | Ablation A7 (Fixed-Horizon Kaplan) & Phê phán Table A6 (A8)",
        9,
        "Nguồn: team_a/results/ablation/comparison.csv, team_a/figures/a7_kaplan_fixed_150m.png & team_a/reports/a8_table_a6_review.md.",
    )
    s9.shapes.add_picture(str(TEAM_A / "figures" / "a7_kaplan_fixed_150m.png"), Inches(0.45), Inches(1.15), width=Inches(6.95))

    add_text(s9, 7.6, 1.15, 5.2, 0.35, "A7: FIXED 150M vs. MATCHED COSINE (EVAL LOSS)", 13.5, BLUE, True)
    t9_rows = [("Model", "Tokens", "Matched", "Fixed-150M", "Delta")]
    for r in a7_rows:
        t9_rows.append((
            r["model"],
            f"{int(r['matched_tokens'])/1e6:.2f}M",
            f"{float(r['matched_horizon_eval_loss']):.4f}",
            f"{float(r['fixed_horizon_eval_loss_at_matched_tokens']):.4f}",
            f"{float(r['fixed_minus_matched_nats']):+.4f}",
        ))
    t9 = s9.shapes.add_table(len(t9_rows), 5, Inches(7.6), Inches(1.55), Inches(5.15), Inches(2.25)).table
    style_table(t9, (0.8, 1.05, 1.05, 1.15, 1.1), t9_rows, font_size=12, header_size=11.5)

    add_card(s9, 7.6, 3.95, 5.15, 1.32, PALE)
    add_text(
        s9, 7.78, 4.05, 4.8, 1.15,
        "Diễn giải A7: Cả 4 delta đều âm (-0.174 đến -1.178 nat/token) → chưa ủng hộ giả thuyết fixed-horizon làm tăng loss ở budget nhỏ. "
        "Lưu ý nhiễu biến: fixed-150M dùng 137 bước warmup so với 4–18 bước ở matched baseline.",
        12, NAVY,
    )

    add_card(s9, 7.6, 5.42, 5.15, 1.4, PALE)
    add_text(s9, 7.78, 5.5, 4.8, 0.3, "A8: KIỂM TRA LẠI TABLE A6 (MMLU 57 TASKS)", 12.5, BLUE, True)
    add_text(
        s9, 7.78, 5.82, 4.8, 0.92,
        "Tính lại từ số hiển thị Table A6: Chinchilla = 67.64% (khớp 67.6%), Gopher = 60.61% → chênh +7.03 pp (bài báo ghi +7.6%), "
        "còn số lượt thắng/thua/hòa (51/4/2) khớp hoàn toàn.",
        12, NAVY,
    )

    # ------------------------------------------------------------------
    # Slide 10 (Member C): Tổng hợp Đối chiếu 3 Nguồn & Kết luận (C7)
    # ------------------------------------------------------------------
    s10 = add_slide_base(
        prs,
        "10 | Tổng hợp Đối chiếu 3 Nguồn & Kết luận Nhóm 17 (C7)",
        10,
        f"Đồng bộ đầy đủ {valid_runs}/{total_planned} run cho cả Approach 2 & Approach 3 | Nguồn: results/comparison_3_sources.json.",
    )
    t10_rows = [("Nguồn / Phương pháp", "a", "b", "10× C (N / D)", "N_opt @ 1e16", "D/N @ 1e16")]
    for item in comparison["summary_table"]:
        a_v = item.get("a")
        b_v = item.get("b")
        m = item.get("10x_compute_multipliers", {})
        m_n = m.get("N_opt_multiplier")
        m_d = m.get("D_opt_multiplier")
        n16 = item.get("N_opt_at_1e16")
        dn16 = item.get("tokens_per_param_at_1e16")
        t10_rows.append((
            item["source"],
            f"{a_v:.4f}" if a_v is not None else "n/a",
            f"{b_v:.4f}" if b_v is not None else "n/a",
            f"{m_n:.2f}× / {m_d:.2f}×" if (m_n is not None and m_d is not None) else "n/a",
            f"{n16:,.0f}" if n16 is not None else "n/a",
            f"{dn16:.2f}" if dn16 is not None else "n/a",
        ))
    t10 = s10.shapes.add_table(len(t10_rows), 6, Inches(0.6), Inches(1.15), Inches(12.1), Inches(3.65)).table
    style_table(t10, (4.3, 1.1, 1.1, 1.9, 2.0, 1.7), t10_rows, font_size=12, header_size=12, highlight_row=6)

    n16_vals = [x["N_opt_at_1e16"] for x in (s2_eval, s2_train, s3_primary)]
    dn16_vals = [x["tokens_per_param_at_1e16"] for x in (s2_eval, s2_train, s3_primary)]

    add_card(s10, 0.6, 4.98, 12.1, 1.9, PALE)
    add_text(s10, 0.85, 5.08, 11.6, 0.32, f"KẾT LUẬN TỔNG HỢP ({valid_runs}/{total_planned} RUN THỰC NGHIỆM)", 14, BLUE, True)
    add_bullets(
        s10, 0.85, 5.42, 11.6, 1.4,
        [
            f"Đồng thuận hai phương pháp: IsoFLOP cho a={s2_train['a']:.4f} (train) / {s2_eval['a']:.4f} (eval); Approach 3 cho a={s3_primary['a']:.4f} (eval) / {s3_train['a']:.4f} (train), nằm giữa Chinchilla (0.46–0.49) và Kaplan (0.73).",
            f"Tại C=1e16 FLOPs, cả hai phương pháp hội tụ gần quy tắc Chinchilla (~20 tok/param): N_opt ≈ {min(n16_vals)/1e6:.2f}M–{max(n16_vals)/1e6:.2f}M và D/N ≈ {min(dn16_vals):.1f}–{max(dn16_vals):.1f} tokens/parameter.",
            f"Ngoại suy C6 (C<1e16 → 1e16) đạt sai số phân bổ chỉ {acmp['N_opt']['signed_pct_error']:+.2f}% (N_opt) và {acmp['D_opt']['signed_pct_error']:+.2f}% (D_opt); tách nonembed L3 cho thấy embedding (5–57%) và TinyStories (β≈{fit_params['beta']:.2f}) là nguyên nhân đẩy a > 0.5.",
        ],
        13, space_after=5,
    )

    DECK_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(DECK_PATH)
    return DECK_PATH


if __name__ == "__main__":
    print(f"Created {build_final_deck()}")
