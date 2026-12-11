"""Build the four-slide PowerPoint section for Member C (Approach 3 & 3-Source Comparison)."""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DECK_PATH = ROOT / "slides" / "member_c_parametric.pptx"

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


def add_bullets(slide, x, y, w, h, items, size=16, space_after=11):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.10)
    frame.margin_right = Inches(0.08)
    frame.margin_top = Inches(0.06)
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


def style_table(table, col_widths, rows, font_size=13, header_size=13, highlight_row=None):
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


def build_deck() -> Path:
    paper_rep = json.loads((RESULTS / "L0_paper_replication.json").read_text(encoding="utf-8"))
    fit_params = json.loads((RESULTS / "approach3_fit_params.json").read_text(encoding="utf-8"))
    comparison = json.loads((RESULTS / "comparison_3_sources.json").read_text(encoding="utf-8"))
    contour_img = FIGURES / "fig_approach3_contour.png"
    if not contour_img.is_file():
        raise FileNotFoundError(f"Missing contour figure: {contour_img}")

    n_runs = int(fit_params["num_points"])
    extrap = comparison["extrapolation_c1e16"]
    acmp = extrap["allocation_comparison"]
    heval = extrap["holdout_loss_evaluation"]
    s3_primary = comparison["source_3_parametric"]["primary"]
    s3_train = comparison["source_3_parametric"]["alternate_loss_type"]
    s2_eval = comparison["source_2_isoflop"]["eval_loss"]
    s2_train = comparison["source_2_isoflop"]["train_loss"]
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # ------------------------------------------------------------------
    # Slide 1: Tiêu đề & Câu hỏi nghiên cứu
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    s1.background.fill.solid()
    s1.background.fill.fore_color.rgb = WHITE
    add_card(s1, 0.0, 0.0, 13.333, 2.35, NAVY)
    add_text(
        s1, 0.7, 0.35, 11.9, 0.4,
        "HỆ THỐNG THÔNG MINH (22Nh10) — NHÓM 17 | GVHD: TS. NINH KHÁNH DUY",
        13, RGBColor(191, 219, 254), True,
    )
    add_text(
        s1, 0.7, 0.85, 11.9, 0.85,
        "Tái hiện & Kiểm chứng Chinchilla Scaling Laws\ntrên Mô hình Transformer Cỡ nhỏ (TinyStories)",
        28, WHITE, True,
    )
    add_text(
        s1, 0.7, 1.85, 11.9, 0.35,
        "Mảng C (Approach 3 — Parametric Loss, Ngoại suy & Đối chiếu 3 nguồn) | Nguyễn Văn An",
        13, RGBColor(226, 232, 240),
    )

    add_card(s1, 0.7, 2.75, 5.8, 3.6, PALE)
    add_text(s1, 0.95, 2.95, 5.3, 0.4, "CÂU HỎI NGHIÊN CỨU TRUNG TÂM", 15, BLUE, True)
    add_bullets(
        s1, 0.95, 3.45, 5.3, 2.7,
        [
            "Với ngân sách tính toán cố định C ≈ 6ND, nên chia tỷ lệ số tham số (N) và số token (D) như thế nào để cực tiểu hóa loss?",
            "Kaplan et al. (2020): ưu tiên tăng N mạnh hơn D (a = 0.73, b = 0.27).",
            "Hoffmann et al. (2022 - Chinchilla): tăng cân bằng N và D (a ≈ b ≈ 0.50; Approach 3 bài báo: a = 0.46, b = 0.54).",
        ],
        15,
    )

    add_card(s1, 6.85, 2.75, 5.8, 3.6, PALE)
    add_text(s1, 7.1, 2.95, 5.3, 0.4, "ĐÓNG GÓP CỦA MẢNG C", 15, BLUE, True)
    add_bullets(
        s1, 7.1, 3.45, 5.3, 2.7,
        [
            "L0: Tái lập chính xác Eq. 4, Eq. 10, Table 3 & kiểm chứng synthetic (< 0.15% sai số).",
            f"C5: Khớp L̂(N,D) = E + A/N^α + B/D^β trên đủ {n_runs}/24 run & vẽ contour 300 DPI.",
            f"C6 & C7: Kiểm định ngoại suy C < 1e16 → 1e16 (N_opt sai số {acmp['N_opt']['signed_pct_error']:+.2f}%), đối chiếu 3 nguồn & Calculator.",
        ],
        15,
    )
    add_text(
        s1, 0.7, 6.62, 11.9, 0.35,
        f"Hoàn tất thực nghiệm: {n_runs}/24 run trên 5 ngân sách compute (1e14, 3e14, 1e15, 3e15, 1e16 FLOPs).",
        12, GREEN_DARK, True,
    )
    add_text(s1, 12.2, 7.08, 0.55, 0.25, "01", 10, BLUE, True, PP_ALIGN.RIGHT)

    # ------------------------------------------------------------------
    # Slide 2: L0 Tái lập bài báo gốc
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
            "Synthetic check (24 điểm, noise σ=0.002): khôi phục đủ 8 tham số với sai số tối đa 0.148%.",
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
    # Slide 7: Approach 3 Contour & Ngoại suy
    # ------------------------------------------------------------------
    s7 = add_slide_base(
        prs,
        "07 | Approach 3: Đường đồng mức & Kiểm định ngoại suy (C5, C6)",
        7,
        f"Kết quả khớp đầy đủ {n_runs}/24 run thực nghiệm | Nguồn: results/approach3_fit_params.json, figures/fig_approach3_contour.png",
    )
    s7.shapes.add_picture(str(contour_img), Inches(0.45), Inches(1.12), width=Inches(7.35))

    add_card(s7, 8.0, 1.12, 4.8, 2.5, PALE)
    add_text(s7, 8.2, 1.24, 4.45, 0.35, f"KẾT QUẢ KHỚP ({n_runs}/24 RUN THỰC NGHIỆM)", 14, BLUE, True)
    add_bullets(
        s7, 8.2, 1.60, 4.45, 1.9,
        [
            f"E={fit_params['E']:.4f}, A={fit_params['A']:.2f}, B={fit_params['B']:,.2f}",
            f"α={fit_params['alpha']:.4f}, β={fit_params['beta']:.4f} → a={fit_params['a']:.4f}, b={fit_params['b']:.4f}",
            f"R² = {fit_params['fit_quality']['r2']:.4f}, RMSE = {fit_params['fit_quality']['rmse']:.4f}, MAE = {fit_params['fit_quality']['mae']:.4f}",
        ],
        13, space_after=5,
    )

    add_text(s7, 8.0, 3.72, 4.8, 0.35, "NGOẠI SUY C < 1e16 → C = 1e16 (C6)", 14, BLUE, True)
    t7_rows = [
        ("Đại lượng", f"Extrap ({extrap['num_train_points']} run)", f"Full ({n_runs} run)", "Sai số"),
        ("N_opt", f"{acmp['N_opt']['extrapolated']/1e6:.2f}M", f"{acmp['N_opt']['full_fit']/1e6:.2f}M",
         f"{acmp['N_opt']['signed_pct_error']:+.2f}%"),
        ("D_opt", f"{acmp['D_opt']['extrapolated']/1e6:.1f}M", f"{acmp['D_opt']['full_fit']/1e6:.1f}M",
         f"{acmp['D_opt']['signed_pct_error']:+.2f}%"),
        ("Loss L̂", f"{acmp['predicted_loss']['extrapolated']:.4f}", f"{acmp['predicted_loss']['full_fit']:.4f}",
         f"{acmp['predicted_loss']['signed_pct_error']:+.2f}%"),
    ]
    t7 = s7.shapes.add_table(len(t7_rows), 4, Inches(8.0), Inches(4.1), Inches(4.8), Inches(2.0)).table
    style_table(t7, (1.15, 1.25, 1.25, 1.15), t7_rows, font_size=12, header_size=12, highlight_row=1)

    add_text(
        s7, 8.0, 6.18, 4.8, 0.72,
        f"Holdout C=1e16 ({extrap['num_holdout_points']} run): RMSE={heval['holdout_rmse_extrap']:.4f}, MAPE={heval['holdout_mape_extrap_pct']:.2f}%.\n"
        f"Bổ sung đủ dải 1e15 & 3e15 giúp sai số ngoại suy N_opt chỉ còn {acmp['N_opt']['signed_pct_error']:+.2f}%.",
        11.5, GREEN_DARK, True,
    )

    # ------------------------------------------------------------------
    # Slide 10: Tổng hợp 3 nguồn & Kết luận
    # ------------------------------------------------------------------
    s10 = add_slide_base(
        prs,
        "10 | Tổng hợp Đối chiếu 3 Nguồn & Kết luận (C7)",
        10,
        f"Tổng hợp đầy đủ {n_runs}/24 run thực nghiệm | Nguồn: results/comparison_3_sources.json",
    )

    t10_rows = [
        ("Nguồn / Phương pháp", "a", "b", "10× C (N / D)", "N_opt @ 1e16", "D/N @ 1e16"),
    ]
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

    t10 = s10.shapes.add_table(len(t10_rows), 6, Inches(0.6), Inches(1.2), Inches(12.1), Inches(3.7)).table
    style_table(t10, (4.3, 1.1, 1.1, 1.9, 2.0, 1.7), t10_rows, font_size=12, header_size=12, highlight_row=6)

    n16_vals = [x["N_opt_at_1e16"] for x in (s2_eval, s2_train, s3_primary, s3_train)]
    dn16_vals = [x["tokens_per_param_at_1e16"] for x in (s2_eval, s2_train, s3_primary, s3_train)]
    add_card(s10, 0.6, 5.1, 12.1, 1.78, PALE)
    add_text(s10, 0.85, 5.22, 11.6, 0.35, f"KẾT LUẬN TỔNG HỢP ({n_runs}/24 RUN THỰC NGHIỆM)", 14, BLUE, True)
    add_bullets(
        s10, 0.85, 5.6, 11.6, 1.2,
        [
            f"Trên TinyStories (24/24 run), Approach 3 cho a={s3_primary['a']:.4f} (eval) / {s3_train['a']:.4f} (train), nhất quán với IsoFLOP (a≈{s2_train['a']:.3f}–{s2_eval['a']:.3f}) và nằm giữa Chinchilla (0.46) với Kaplan (0.73); tại C=1e16 đề xuất N_opt≈{min(n16_vals)/1e6:.2f}M–{max(n16_vals)/1e6:.2f}M, D/N≈{min(dn16_vals):.1f}–{max(dn16_vals):.1f}.",
            f"Kiểm định ngoại suy C6 (19 run C<1e16 → 1e16) đạt sai số phân bổ N_opt chỉ {acmp['N_opt']['signed_pct_error']:+.2f}% và D_opt {acmp['D_opt']['signed_pct_error']:+.2f}%, khẳng định độ tin cậy của mô hình tham số Approach 3.",
        ],
        13.5, space_after=6,
    )

    DECK_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(DECK_PATH)
    return DECK_PATH


if __name__ == "__main__":
    print(f"Created {build_deck()}")
