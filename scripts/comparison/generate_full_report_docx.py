"""Generate the peer-review-revised academic research report (.docx) for the
Vietnam Traffic Sign Recognition project.

Addresses all reviewer comments:
  - Removes Canny/HOG from active pipeline descriptions (kept strictly as Stage 2-3 exploratory notes).
  - Fixes all figure/caption mismatches, trims Chapter 6 to core figures, moves training/PR/CM curves & Stage 2 ablation to Appendices.
  - Adds Related Work, Abbreviations, Lists of Tables & Figures, complete Hyperparameter Table, exact Ryzen 5 3600 FPS protocol,
    2,000-resample Bootstrap 95% CIs, all 4 detectors at conf=0.25/0.35/0.45, 48-box manual Roboflow label audit,
    dedicated Limitations section, and IEEE References.

Output:
    docs/BAO_CAO_NGHIEN_CUU_TRAFFIC_SIGN_VN_v3.docx
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[2]
OUT_DOCX = ROOT / "docs" / "BAO_CAO_NGHIEN_CUU_TRAFFIC_SIGN_VN_v4.docx"
COMP_DIR = ROOT / "reports" / "comparison"
AUG_DIR = ROOT / "data" / "processed" / "clean_v2_aug"
ABLATION_CSV = ROOT / "reports" / "preprocessing" / "tables" / "ablation_results.csv"


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=75, bottom=75, left=105, right=105) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_page_number(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def configure_styles(doc: Document) -> None:
    for section in doc.sections:
        section.top_margin = Cm(2.3)
        section.bottom_margin = Cm(2.3)
        section.left_margin = Cm(2.7)
        section.right_margin = Cm(2.0)
        section.different_first_page_header_footer = True

        hdr = section.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r_h = hdr.add_run("Báo cáo Nghiên cứu Thị giác Máy tính — Nhận diện Biển báo Giao thông Việt Nam")
        r_h.font.name = "Times New Roman"
        r_h.font.size = Pt(9.5)
        r_h.font.italic = True
        r_h.font.color.rgb = RGBColor(100, 116, 139)

        ftr = section.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_f1 = ftr.add_run("Trang ")
        r_f1.font.name = "Times New Roman"
        r_f1.font.size = Pt(10)
        r_f2 = ftr.add_run()
        r_f2.font.name = "Times New Roman"
        r_f2.font.size = Pt(10)
        add_page_number(r_f2)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.32
    normal.paragraph_format.space_after = Pt(6)

    for level, size, color in [
        ("Heading 1", 15.5, RGBColor(15, 23, 42)),
        ("Heading 2", 13.5, RGBColor(30, 58, 138)),
        ("Heading 3", 12.0, RGBColor(51, 65, 85)),
    ]:
        st = doc.styles[level]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(13)
        st.paragraph_format.space_after = Pt(5)
        st.paragraph_format.keep_with_next = True


def add_p(doc: Document, text: str, *, bold_prefix: str = "", space_after: float = 6) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.32
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
    p.add_run(text)


def add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.28
    p.paragraph_format.space_after = Pt(4)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
    p.add_run(text)


def add_callout(doc: Document, title: str, body: str, fill_hex: str = "EFF6FF") -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, fill_hex)
    set_cell_margins(cell, top=115, bottom=115, left=170, right=170)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(4)
    r1 = p.add_run(title + "\n")
    r1.bold = True
    r1.font.color.rgb = RGBColor(30, 58, 138)
    p.add_run(body)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_styled_table(
    doc: Document,
    caption: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    col_widths_cm: Sequence[float] | None = None,
    font_size: float = 9.3,
) -> None:
    if caption:
        p_cap = doc.add_paragraph()
        p_cap.paragraph_format.space_before = Pt(6)
        p_cap.paragraph_format.space_after = Pt(3)
        p_cap.paragraph_format.keep_with_next = True
        rc = p_cap.add_run(caption)
        rc.bold = True
        rc.font.size = Pt(10.5)
        rc.font.color.rgb = RGBColor(30, 58, 138)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"

    hdr_cells = tbl.rows[0].cells
    for j, h_text in enumerate(headers):
        cell = hdr_cells[j]
        set_cell_shading(cell, "1E3A8A")
        set_cell_margins(cell, top=80, bottom=80, left=80, right=80)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(h_text))
        r.bold = True
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(255, 255, 255)

    for i, row_data in enumerate(rows):
        row_cells = tbl.rows[i + 1].cells
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_data):
            cell = row_cells[j]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.size = Pt(font_size)

    if col_widths_cm:
        for row in tbl.rows:
            for j, w_cm in enumerate(col_widths_cm):
                row.cells[j].width = Cm(w_cm)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, rel_path: str, caption: str, width_in: float = 5.7) -> None:
    img_path = ROOT / rel_path
    if not img_path.is_file():
        raise FileNotFoundError(f"Missing expected figure: {img_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.size = Pt(10.5)
    rc.font.color.rgb = RGBColor(71, 85, 105)


def build_front_matter(doc: Document, aug_meta: dict) -> None:
    for _ in range(3):
        doc.add_paragraph()
    p0 = doc.add_paragraph()
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r0 = p0.add_run("BÁO CÁO BÀI TẬP LỚN MÔN THỊ GIÁC MÁY TÍNH\n")
    r0.bold = True
    r0.font.size = Pt(15)
    r0.font.color.rgb = RGBColor(30, 58, 138)

    doc.add_paragraph()
    p1 = doc.add_paragraph()
    p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p1.add_run("NHẬN DIỆN VÀ THEO DÕI BIỂN BÁO GIAO THÔNG VIỆT NAM:\nSO SÁNH ĐA THẾ HỆ MÔ HÌNH VÀ TĂNG CƯỜNG DỮ LIỆU ĐỊNH HƯỚNG")
    r1.bold = True
    r1.font.size = Pt(19)
    r1.font.color.rgb = RGBColor(15, 23, 42)

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = p2.add_run(
        "Từ Xử lý Ảnh Cổ điển (Gaussian / HSV / Morphology / Contour / NMS + Gate + 32×32 RGB Flatten SVM),\n"
        "Học sâu Phân loại (TrafficSignCNN, ResNet18) đến Phát hiện End-to-End (YOLO11n, RT-DETR-L),\n"
        "Tăng cường Dữ liệu Phân vị Q1/Q2 và Hệ thống Video Thời gian thực (ByteTrack + Streamlit)"
    )
    r2.italic = True
    r2.font.size = Pt(11.8)
    r2.font.color.rgb = RGBColor(71, 85, 105)

    for _ in range(3):
        doc.add_paragraph()

    add_styled_table(
        doc,
        "",
        ["Thành phần", "Thông số cốt lõi"],
        [
            ["Phạm vi bài toán", "52 lớp biển báo giao thông Việt Nam (ID 0–51)"],
            ["Tập chuẩn sạch (clean_v1)", "1.839 ảnh train (4.848 bbox) / 355 ảnh val cố định (805 bbox; 802 crop val)"],
            ["Tập tăng cường (clean_v2_aug)", f"{aug_meta['clean_v2_aug_train_images']} ảnh train / {aug_meta['clean_v2_aug_val_images']} ảnh val cố định (Q1={aug_meta['q1_f1_mean']:.4f}, Q2={aug_meta['q2_median_f1_mean']:.4f})"],
            ["Các mô hình đối chứng", "Balanced SVM, TrafficSignCNN, ResNet18, YOLO11n (v1/v2), RT-DETR-L (v1/v2)"],
            ["Phần cứng đo suy luận", "CPU AMD Ryzen 5 3600 (6 nhân / 12 luồng); Huấn luyện detector trên Tesla T4 GPU"],
        ],
        col_widths_cm=[5.5, 10.5],
        font_size=10.2,
    )
    doc.add_page_break()

    # Tóm tắt ngắn gọn, chính xác
    doc.add_heading("TÓM TẮT NGHIÊN CỨU (ABSTRACT)", level=1)
    add_p(
        doc,
        "Nghiên cứu này giải quyết bài toán nhận diện biển báo giao thông Việt Nam (52 lớp) trên ảnh toàn cảnh đường phố. "
        "Tập dữ liệu chuẩn clean_v1 (1.839 ảnh train; 355 ảnh validation với 805 nhãn và 802 mẫu crop) được làm sạch trùng lặp MD5 và chia theo cụm thời gian bằng pHash + StratifiedGroupKFold. "
        "Ở bài toán phát hiện End-to-End (IoU ≥ 0,5, conf = 0,25), pipeline 2-Stage cổ điển (Gaussian + HSV + Morphology + Contour + NMS + Background Gate + Balanced SVM trên vector 32×32 RGB Flatten) "
        "chỉ đạt Micro-F1 10,36% (1.062 FP); khi thay bộ phân loại bằng TrafficSignCNN (91,27% Crop Acc) và ResNet18 (97,13% Crop Acc), Micro-F1 vẫn bị trần ở 20,72% và 23,87% do Candidate Generator chỉ phủ được 39,6% biển thật. "
        "Chuyển sang detector End-to-End đưa Micro-F1 lên 73,99% với YOLO11n (mAP@50 = 79,83%, 19,29 FPS CPU) và 76,32% với RT-DETR-L (mAP@50 = 84,85%, 1,95 FPS CPU). "
        "Áp dụng gói cải tiến dữ liệu & cấu hình clean_v2_aug theo phân vị Q1/Q2 kèm fliplr = 0,0 giúp YOLO11n v2 tăng Micro-F1 thêm 8,70 điểm phần trăm lên 82,69% (CI 95% Bootstrap: [+6,66; +10,89] điểm %; giảm FP từ 285 xuống 154; mAP@50 của best.pt đạt 82,94%), "
        "nhưng Recall nhóm biển nhỏ (<32×32 px) giảm từ 75,00% xuống 70,96%. Ngược lại, RT-DETR-L v2 tăng mAP@50 lên 87,44% và Recall lên 93,79%, song tại conf = 0,25 lượng FP tăng (370 → 435) khiến Micro-F1 đạt 75,69% (chênh lệch -0,63 điểm % không có ý nghĩa thống kê, CI 95%: [-2,65; +1,49]). "
        "Do tập val được sử dụng cho cả bước chọn ngưỡng Q1/Q2 lẫn đánh giá v2, kết quả v2 cần được kiểm chứng thêm trên tập test độc lập hoàn toàn.",
    )

    # Danh mục chữ viết tắt
    doc.add_heading("DANH MỤC CHỮ VIẾT TẮT", level=1)
    add_styled_table(
        doc,
        "",
        ["Viết tắt", "Thuật ngữ đầy đủ", "Ý nghĩa trong báo cáo"],
        [
            ["ADAS", "Advanced Driver Assistance Systems", "Hệ thống hỗ trợ lái xe nâng cao"],
            ["AP / mAP", "Average Precision / mean Average Precision", "Độ chính xác trung bình theo diện tích đường cong P–R"],
            ["CI", "Confidence Interval", "Khoảng tin cậy thống kê (ước lượng bằng Bootstrap)"],
            ["CLAHE", "Contrast Limited Adaptive Histogram Equalization", "Cân bằng histogram thích nghi giới hạn tương phản"],
            ["CNN", "Convolutional Neural Network", "Mạng nơ-ron tích chập"],
            ["DETR / RT-DETR", "Real-Time DEtection Transformer", "Bộ phát hiện đối tượng Transformer thời gian thực"],
            ["E2E", "End-to-End", "Đánh giá/huấn luyện đầu cuối từ ảnh toàn cảnh đường phố"],
            ["FP / FN / TP", "False Positive / False Negative / True Positive", "Báo nhầm / Bỏ sót / Phát hiện đúng (tại IoU ≥ 0,5)"],
            ["HOG", "Histogram of Oriented Gradients", "Đặc trưng hướng gradient (chỉ dùng ở bước thăm dò Stage 2–3)"],
            ["HPO", "Hyperparameter Optimization", "Tinh chỉnh siêu tham số huấn luyện"],
            ["HSV", "Hue – Saturation – Value", "Không gian màu Sắc độ – Độ bão hòa – Cường độ sáng"],
            ["IoU", "Intersection over Union", "Tỷ số diện tích giao trên hợp giữa hai khung bao"],
            ["NMS", "Non-Maximum Suppression", "Triệt tiêu phi cực đại để loại khung bao trùng lặp"],
            ["pHash", "Perceptual Hash", "Mã băm cảm nhận dùng phát hiện ảnh gần trùng lặp"],
            ["QCVN", "QCVN 41:2019/BGTVT", "Quy chuẩn kỹ thuật quốc gia về báo hiệu đường bộ Việt Nam"],
            ["SVM", "Support Vector Machine", "Máy vector hỗ trợ"],
        ],
        col_widths_cm=[3.2, 6.3, 6.5],
        font_size=9.2,
    )

    doc.add_heading("DANH MỤC BẢNG BIỂU VÀ HÌNH MINH HỌA CHÍNH", level=1)
    add_bullet(doc, "Các bảng chính: ", "Bảng 3.1 (Quy mô & kích thước clean_v1); Bảng 3.2 (Tiền xử lý theo nhánh); Bảng 4.1 (Thành phần pipeline 2-Stage cổ điển); Bảng 5.1 (Siêu tham số huấn luyện 5 mô hình & v1/v2); Bảng 5.2 (Giao thức đo FPS trên Ryzen 5 3600); Bảng 6.1 (Đối sánh 5 mô hình trên clean_v1); Bảng 6.2 (Đối sánh clean_v1 vs clean_v2_aug kèm Bootstrap CI 95%); Bảng 7.1 (Phân tích theo kích thước Bbox); Bảng 7.2 (Độ nhạy theo ngưỡng conf 0,25 / 0,35 / 0,45 của cả 4 detector); Bảng 7.3 (Top cặp nhầm lẫn); Phụ lục A, B, C.")
    add_bullet(doc, "Các hình chính: ", "Hình 3.1–3.3 (Danh mục 52 lớp, 8 bối cảnh ca khó độc lập, so sánh 32/64/96 & BORDER_REPLICATE); Hình 4.1 (Minh họa thực tế các bước Candidate Generator); Hình 6.1–6.7 (Kết quả Crop, Phễu lọc 355 ảnh val, HPO, Đối sánh 5 mô hình E2E, Đánh đổi tốc độ, F1 trên 16 lớp tiêu biểu, Đối sánh v1 vs v2); Hình 7.1–7.2 (Recall theo kích thước Bbox & Đối sánh định tính trên cùng 3 cảnh val); Phụ lục C, D (Thăm dò tiền xử lý, đường cong huấn luyện, PR, ma trận nhầm lẫn và lưới kiểm tra 48 mẫu Roboflow).")
    doc.add_page_break()


def main() -> None:
    doc = Document()
    configure_styles(doc)

    summary_df = pd.read_csv(COMP_DIR / "model_comparison_summary.csv")
    size_df = pd.read_csv(COMP_DIR / "bbox_size_metrics.csv")
    conf_pairs_df = pd.read_csv(COMP_DIR / "top10_confusion_pairs.csv")
    multi_conf_df = pd.read_csv(COMP_DIR / "detector_conf_and_bootstrap.csv")
    ci_summary = json.loads((COMP_DIR / "bootstrap_ci_summary.json").read_text(encoding="utf-8"))
    aug_summary_df = pd.read_csv(AUG_DIR / "clean_v2_aug_summary.csv")
    aug_meta = json.loads((AUG_DIR / "build_metadata.json").read_text(encoding="utf-8"))
    ablation_df = pd.read_csv(ABLATION_CSV)

    y_v1_df = pd.read_csv(COMP_DIR / "yolo_clean_val_per_class.csv")
    y_v2_df = pd.read_csv(COMP_DIR / "yolo_clean_v2_aug_val_per_class.csv")
    r_v1_df = pd.read_csv(COMP_DIR / "rtdetr_clean_val_per_class.csv")
    r_v2_df = pd.read_csv(COMP_DIR / "rtdetr_clean_v2_aug_val_per_class.csv")

    build_front_matter(doc, aug_meta)

    # ==================== CHƯƠNG 1: MỞ ĐẦU ====================
    doc.add_heading("CHƯƠNG 1. MỞ ĐẦU", level=1)
    doc.add_heading("1.1. Đặt vấn đề và bối cảnh thực tế", level=2)
    add_p(
        doc,
        "Nhận diện biển báo giao thông (Traffic Sign Recognition — TSR) là bài toán thị giác máy tính cốt lõi trong các hệ thống hỗ trợ lái xe nâng cao (ADAS) "
        "và giám sát giao thông. Tại Việt Nam, hệ thống biển báo tuân theo QCVN 41:2019/BGTVT nhưng hoạt động trong bối cảnh đường phố phức tạp hơn nhiều so với các bộ dữ liệu chuẩn châu Âu: "
        "mật độ xe máy cao gây che khuất một phần, bảng hiệu cửa hàng ven đường sử dụng dày đặc hai tông màu đỏ và xanh dương trùng với màu biển báo, ánh sáng biến thiên mạnh dưới bóng cây, "
        "và nhiều biển báo thường được lắp chồng sát nhau trên cùng một cột.",
    )

    doc.add_heading("1.2. Các thách thức kỹ thuật cốt lõi", level=2)
    add_bullet(doc, "1) Biển báo kích thước nhỏ (Small Objects): ", "Trên tập kiểm định clean_v1 (355 ảnh, 960×540), có 272/805 nhãn (33,8%) có diện tích nhỏ hơn 32×32 pixel.")
    add_bullet(doc, "2) Mất cân bằng lớp (Class Imbalance): ", "Phân bố mẫu giữa 52 lớp rất lệch; các lớp phổ biến có hàng trăm mẫu trong khi 9/52 lớp hiếm không có mẫu nào trên tập validation.")
    add_bullet(doc, "3) Tính đối xứng ngữ nghĩa: ", "Các cặp biển chỉ hướng (Cấm rẽ trái / Cấm rẽ phải, Chỗ ngoặt vòng trái / vòng phải) bị đảo ngược ý nghĩa nếu áp dụng phép lật ảnh ngang (fliplr).")
    add_bullet(doc, "4) Rò rỉ dữ liệu chuỗi video (Temporal Leakage): ", "Ảnh trích xuất từ camera hành trình chứa nhiều khung hình liên tiếp gần giống nhau; nếu chia ngẫu nhiên theo ảnh đơn lẻ sẽ làm phồng giả tạo độ chính xác kiểm định.")

    doc.add_heading("1.3. Mục tiêu, phạm vi và đóng góp của báo cáo", level=2)
    add_bullet(doc, "Phạm vi: ", "Khảo sát 52 lớp biển báo giao thông Việt Nam trên hai bài toán: Phân loại ảnh crop (802 mẫu val thuộc 43 lớp có mặt) và Phát hiện đối tượng End-to-End (355 ảnh val, 805 GT boxes).")
    add_bullet(doc, "Đóng góp thực nghiệm: ", "(1) Chuẩn hóa tập dữ liệu sạch clean_v1 chống rò rỉ cụm frame; (2) Đối sánh có hệ thống 5 mô hình từ 2-Stage cổ điển đến YOLO11n và RT-DETR-L kèm phân tích phễu lọc ứng viên; (3) Đánh giá gói tăng cường dữ liệu định hướng phân vị Q1/Q2 (clean_v2_aug) với khoảng tin cậy Bootstrap 95%, kiểm định thủ công mẫu nhãn ánh xạ và phân tích đa ngưỡng conf; (4) Đóng gói pipeline video ByteTrack và ứng dụng Web Streamlit.")
    doc.add_page_break()

    # ==================== CHƯƠNG 2: CÔNG TRÌNH LIÊN QUAN & CƠ SỞ LÝ THUYẾT ====================
    doc.add_heading("CHƯƠNG 2. CÔNG TRÌNH LIÊN QUAN, CƠ SỞ LÝ THUYẾT VÀ CHỈ SỐ ĐÁNH GIÁ", level=1)
    doc.add_heading("2.1. Tổng quan các công trình liên quan", level=2)
    add_p(
        doc,
        "Lĩnh vực nhận diện biển báo giao thông đã phát triển qua ba giai đoạn rõ rệt. Ở giai đoạn đầu, các hệ thống dựa trên bộ dữ liệu GTSRB của Stallkamp và cộng sự [1] chủ yếu giải bài toán phân loại ảnh đã cắt sẵn bằng đặc trưng màu sắc/hình học kết hợp SVM [2] hoặc các mạng CNN nông. "
        "Khi chuyển sang bài toán phát hiện toàn cảnh có nhiều biển báo nhỏ như bộ dữ liệu TT100K của Zhu và cộng sự [3], các phương pháp đề xuất vùng dựa trên ngưỡng màu HSV và đường bao bộc lộ hạn chế lớn về tỷ lệ báo nhầm trước bối cảnh đô thị. "
        "Giai đoạn hiện đại chứng kiến sự thống trị của hai hướng kiến trúc học sâu End-to-End: (1) họ detector một giai đoạn YOLO [4] tối ưu tốc độ suy luận thời gian thực nhờ dự đoán trực tiếp trên lưới đa tỷ lệ (FPN/PAN); và (2) họ detector dựa trên Transformer khởi đầu từ DETR và cải tiến thành RT-DETR bởi Zhao và cộng sự [5], sử dụng cơ chế chú ý toàn cục và ghép cặp Hungarian để bỏ bước NMS trong huấn luyện. "
        "Trên bài toán theo dõi đối tượng qua video giao thông, ByteTrack của Zhang và cộng sự [6] cho thấy việc tận dụng cả các khung dự đoán điểm tin cậy thấp giúp duy trì quỹ đạo ổn định khi biển báo bị nhòe tạm thời.",
    )

    doc.add_heading("2.2. Cơ sở lý thuyết các phép xử lý ảnh trong nhánh cổ điển", level=2)
    add_bullet(
        doc,
        "1) Làm mượt Gaussian (Gaussian Blur): ",
        "Tích chập ảnh với nhân Gaussian 2D (3×3) trước khi chuyển hệ màu nhằm giảm nhiễu cảm biến tần số cao trên từng pixel.",
    )
    add_bullet(
        doc,
        "2) Phân đoạn màu trong không gian HSV: ",
        "Tách sắc độ (H) khỏi độ bão hòa (S) và cường độ sáng (V), cho phép thiết lập các dải ngưỡng màu tương ứng với ba nhóm biển báo quy chuẩn (Đỏ, Xanh dương, Vàng) ít nhạy với thay đổi độ sáng tổng thể hơn so với RGB.",
    )
    add_bullet(
        doc,
        "3) Biến đổi Hình thái học (Opening & Closing): ",
        "Sử dụng phần tử cấu trúc hình elip (3×3): phép Opening (Co → Giãn) loại bỏ các điểm nhiễu màu đơn lẻ; phép Closing (Giãn → Co) nối liền các khe đứt nhỏ trên viền mặt nạ màu.",
    )
    add_bullet(
        doc,
        "4) Trích xuất Contour hình học và Non-Maximum Suppression (NMS): ",
        "Từ mặt nạ nhị phân sau hình thái học, thuật toán cv2.findContours trích xuất đường bao ngoài, lọc ứng viên theo cạnh tối thiểu (min_side), diện tích contour (min_contour_area) và tỷ lệ khung (Aspect Ratio = w/h). "
        "Mỗi ứng viên được chấm điểm hình học từ độ đặc Solidity = Area / ConvexHullArea và độ tròn Circularity = 4π × Area / Perimeter², sau đó lọc chồng lấn bằng NMS (IoU = 0,45).",
    )
    add_bullet(
        doc,
        "5) Biểu diễn vector phẳng 32×32 RGB Flatten: ",
        "Mỗi vùng ứng viên được cắt vuông, chuyển sang RGB, nội suy vùng (INTER_AREA) về 32×32, chuẩn hóa chia 255,0 về [0, 1] và trải phẳng thành vector 3.072 chiều để giữ trực tiếp phân bố màu sắc không gian cho bộ lọc Gate và SVM.",
    )
    add_bullet(
        doc,
        "6) Các kỹ thuật chỉ dùng ở bước thăm dò giai đoạn đầu (CLAHE, Canny, HOG): ",
        "Ở giai đoạn khảo sát sơ bộ (Stage 2–3 trước khi chốt pipeline clean_v1), nhóm có thử nghiệm cân bằng sáng CLAHE kênh L, dò biên Canny và đặc trưng hướng gradient HOG 64×64. Các phép này không được đưa vào pipeline phát hiện chính thức trên clean_v1 (chi tiết đối chứng trình bày tại Phụ lục C).",
    )

    doc.add_heading("2.3. Cơ sở lý thuyết các mô hình Học máy và Học sâu", level=2)
    add_bullet(
        doc,
        "1) Background Gate (Linear SVM) & Balanced SVM (RBF-SVM) [2]: ",
        "Trên không gian 3.072 chiều của 32×32 RGB Flatten, Background Gate dùng Linear SVM huấn luyện bằng SGD (loss='hinge', L2 penalty) để loại nhanh phần lớn vùng nền; các hộp vượt qua Gate được phân vào 52 lớp bởi SVM nhân RBF K(x, x') = exp(-γ ||x - x'||²) với trọng số lớp cân bằng nghịch đảo tần suất (class_weight='balanced').",
    )
    add_bullet(
        doc,
        "2) TrafficSignCNN (Custom CNN huấn luyện từ đầu): ",
        "Mạng tích chập tuần tự gồm các tầng Conv2D + BatchNorm + ReLU + MaxPool + Dropout tự động học đặc trưng phân cấp từ ảnh crop 64×64, đại diện cho hướng mô hình phân loại cực nhẹ trên CPU.",
    )
    add_bullet(
        doc,
        "3) Transfer Learning với ResNet18 [7]: ",
        "Sử dụng kết nối tắt (Residual Block: y = F(x) + x) giúp lan truyền gradient ổn định và tận dụng trọng số tiền huấn luyện ImageNet1K trên ảnh crop 96×96 nhằm đánh giá mức trần độ chính xác của nhánh phân loại crop.",
    )
    add_bullet(
        doc,
        "4) YOLO11n (Anchor-free One-stage CNN Detector) [4]: ",
        "Dự đoán trực tiếp hộp giới hạn và phân phối lớp trên 3 mức đặc trưng đa tỷ lệ; sử dụng khối C3k2 và cơ chế chú ý không gian C2PSA giúp giữ tốc độ suy luận cao với chỉ ~2,6 triệu tham số.",
    )
    add_bullet(
        doc,
        "5) RT-DETR-L (Real-Time DEtection Transformer) [5]: ",
        "Kết hợp Backbone CNN với Efficient Hybrid Encoder và Transformer Decoder truy vấn bằng tập Object Queries toàn cục, huấn luyện qua ghép cặp Hungarian một-đối-một. Về mặt kiến trúc, cơ chế này không dùng NMS trong huấn luyện và suy luận mặc định; tuy nhiên ở tầng ứng dụng hiển thị khi hạ ngưỡng tin cậy thấp, có thể bật thêm Class-Agnostic NMS để gộp các truy vấn lân cận trùng vị trí.",
    )

    doc.add_heading("2.4. Các chỉ số đánh giá và ước lượng độ bất định", level=2)
    add_bullet(doc, "IoU và ghép khớp TP/FP/FN: ", "IoU = Area(B_p ∩ B_gt) / Area(B_p ∪ B_gt). Dự đoán được sắp giảm dần theo điểm tin cậy và ghép greedy 1-1 với GT cùng lớp chưa dùng tại ngưỡng IoU ≥ 0,5.")
    add_bullet(doc, "Precision, Recall, Micro-F1 và Macro-F1: ", "Micro-F1 tính từ tổng TP, FP, FN toàn tập (phản ánh hiệu năng vận hành tổng thể ở ngưỡng conf cố định); Macro-F1 lấy trung bình cộng F1 của 43 lớp có GT > 0 trên tập val (phản ánh độ đồng đều trên các lớp ít mẫu).")
    add_bullet(doc, "mAP@50 và mAP@50-95: ", "Tích phân diện tích dưới đường cong Precision–Recall lấy trung bình qua các lớp tại IoU = 0,50 và trung bình 10 mức IoU từ 0,50 đến 0,95. Trong Ultralytics, trọng số best.pt được lưu tại epoch đạt điểm fitness = 0,1 × mAP@50 + 0,9 × mAP@50-95 cao nhất.")
    add_bullet(doc, "Khoảng tin cậy Bootstrap 95% [8]: ", "Để định lượng độ bất định do kích thước tập val hữu hạn (355 ảnh, 805 GT), nghiên cứu lấy mẫu có hoàn lại 2.000 lần ở cấp độ ảnh (image-level bootstrap) để ước lượng khoảng tin cậy 95% cho Micro-F1 và độ chênh lệch cặp (v2 − v1).")
    doc.add_page_break()

    # ==================== CHƯƠNG 3: DỮ LIỆU VÀ TIỀN XỬ LÝ ====================
    doc.add_heading("CHƯƠNG 3. DỮ LIỆU VÀ QUY TRÌNH TIỀN XỬ LÝ", level=1)
    doc.add_heading("3.1. Chuẩn hóa tập dữ liệu sạch clean_v1 và đặc trưng phân bố", level=2)
    add_p(
        doc,
        "Tập dữ liệu gốc data/raw/vietnam_traffic_sign/ gồm 52 lớp biển báo Việt Nam (khung hình 960×540). Để ngăn chặn rò rỉ dữ liệu từ các chuỗi frame liên tiếp, "
        "quy trình chuẩn hóa sử dụng mã băm MD5 để loại ảnh trùng tuyệt đối, kết hợp pHash và thứ tự frame để gom cụm cảnh đường phố, sau đó phân chia bằng StratifiedGroupKFold. "
        "Các khung bao vượt biên ảnh được cắt gọn (clip) vào phạm vi hợp lệ thay vì loại bỏ nguyên ảnh.",
    )
    add_styled_table(
        doc,
        "Bảng 3.1: Thống kê quy mô, phân bố kích thước và ràng buộc kiểm định của tập chuẩn clean_v1.",
        ["Hạng mục thống kê", "Tập Train", "Tập Validation", "Ghi chú kiểm định"],
        [
            ["Số lượng ảnh toàn cảnh", "1.839 ảnh", "355 ảnh", "0 trùng lặp MD5; 0 chồng lấn cụm frame giữa train và val"],
            ["Tổng số ground-truth boxes", "4.848 bbox", "805 bbox", "Toàn bộ tọa độ nằm trong biên ảnh sau bước clip"],
            ["Số mẫu bài toán phân loại crop", "4.755 mẫu", "802 mẫu", "Đã lọc bỏ các bbox quá nhỏ (is_tiny) khi cắt mẫu phân loại"],
            ["Số lớp có mặt / Tổng số lớp", "52 / 52 lớp", "43 / 52 lớp", "9 lớp hiếm không xuất hiện ở val (ID: 20, 21, 27, 29, 33, 42, 44, 48, 51)"],
            ["Phân bố kích thước GT trên val", "—", "272 Nhỏ / 443 Vừa / 90 Lớn", "Nhỏ <32×32 px (33,8%); Vừa 32–96 px (55,0%); Lớn ≥96×96 px (11,2%)"],
        ],
        font_size=9.0,
    )
    add_figure(doc, "reports/comparison/all_52_classes_catalog.png", "Hình 3.1: Danh mục trực quan toàn bộ 52 lớp biển báo giao thông Việt Nam trong hệ thống.", width_in=5.8)
    add_figure(doc, "reports/comparison/07_diverse_hard_cases_clean_v1.png", "Hình 3.2: Tám bối cảnh đường phố hoàn toàn khác nhau trong clean_v1 minh họa 4 nhóm thách thức (đa biển, nhòe, thiếu sáng, chói sáng).", width_in=5.8)

    doc.add_heading("3.2. Tiền xử lý dữ liệu tách bạch theo từng nhánh bài toán và mô hình", level=2)
    add_p(
        doc,
        "Quy trình tiền xử lý được thiết kế riêng cho từng nhánh bài toán nhằm đáp ứng đúng yêu cầu đầu vào của từng kiến trúc trên cùng một phép chia train/val:",
    )
    add_styled_table(
        doc,
        "Bảng 3.2: Cấu hình tiền xử lý tách bạch cho nhánh Phát hiện End-to-End và nhánh Phân loại ảnh Crop.",
        ["Nhánh / Mô hình", "Kích thước đầu vào", "Xử lý hình học & Cắt mẫu", "Chuẩn hóa pixel & Biến đổi dữ liệu"],
        [
            ["Detection End-to-End\n(YOLO11n, RT-DETR-L)", "Giữ nguyên ảnh gốc (960×540 / 1920×1080); resize động 640 khi train/val.", "Giữ cả bbox nhỏ và ảnh nền âm (file .txt rỗng); clip bbox vượt biên; chuẩn hóa YOLO [0, 1].", "Online Mosaic, HSV, Scale; ở bản clean_v2_aug đặt fliplr = 0,0, flipud = 0,0."],
            ["Crop Classifier:\nBalanced SVM & Gate", "32×32 (crop)", "Bỏ bbox is_tiny; cắt kèm biên đệm (padding) + cv2.BORDER_REPLICATE tạo khung vuông.", "BGR → RGB; resize 32×32 (INTER_AREA); chia 255,0 về [0, 1] và flatten thành vector 3.072 chiều (blur=false, clahe=false)."],
            ["Crop Classifier:\nTrafficSignCNN", "64×64 (crop)", "Bỏ bbox is_tiny; cắt kèm padding + BORDER_REPLICATE tạo khung vuông 64×64.", "BGR → RGB; chuẩn hóa tuyến tính mean=[0,5; 0,5; 0,5], std=[0,5; 0,5; 0,5]; horizontal_flip = false."],
            ["Crop Classifier:\nResNet18 (Pretrained)", "96×96 (crop)", "Bỏ bbox is_tiny; cắt kèm padding + BORDER_REPLICATE; nội suy 96×96 cho mạng sâu.", "BGR → RGB; chuẩn hóa theo thống kê ImageNet mean=[0,485; 0,456; 0,406], std=[0,229; 0,224; 0,225]; horizontal_flip = false."],
        ],
        font_size=8.9,
    )
    add_p(
        doc,
        "Cơ sở lựa chọn cấu hình tiền xử lý: (1) Nhánh detector giữ nguyên độ phân giải gốc trên đĩa để tránh làm suy giảm chi tiết của nhóm biển nhỏ (<32×32 px, chiếm 33,8% tập val) trước bước phóng/thu nội bộ; "
        "(2) Nhánh phân loại crop loại bỏ các mẫu is_tiny (cạnh nhỏ hơn 10 px; 96 mẫu bị loại trên toàn tập) và mở rộng khung vuông bằng BORDER_REPLICATE thay cho zero-padding: cách này tránh tạo ranh giới độ chói đen gắt ở các biển sát mép ảnh, dù vẫn để lại vệt kéo dài màu biên (streak artifact) tại phần mở rộng ngoài khung hình; "
        "(3) Không áp dụng cân bằng sáng cưỡng bức (CLAHE/HistEq) lên ảnh RGB và tắt phép lật ngang trên tập train phân loại để giữ nguyên hướng ngữ nghĩa của biển báo.",
    )
    add_figure(doc, "reports/preprocessing/figures/crop_sizes_and_border_comparison.png", "Hình 3.3: (A) Kích thước crop đúng tỷ lệ pixel 1:2:3 phóng đại 2× Nearest-Neighbor cho 32×32 (SVM), 64×64 (CNN), 96×96 (ResNet18) trên biển tròn, biển tam giác và biển nhỏ ngay trên ngưỡng lọc 10 px; (B) Đối chứng Zero-padding (cạnh đen gắt) với BORDER_REPLICATE (không có cạnh đen nhưng để lại vệt lặp màu biên) trên 3 biển sát mép ảnh khác nhau.", width_in=6.0)
    doc.add_page_break()

    # ==================== CHƯƠNG 4: PHƯƠNG PHÁP NGHIÊN CỨU ====================
    doc.add_heading("CHƯƠNG 4. PHƯƠNG PHÁP THIẾT LẬP VÀ TĂNG CƯỜNG DỮ LIỆU", level=1)
    doc.add_heading("4.1. Kiến trúc đối chứng 2-Stage Cổ điển vs End-to-End Detector", level=2)
    add_p(
        doc,
        "Để đặt 5 mô hình lên cùng một mặt bằng đánh giá toàn cảnh đường phố, 3 bộ phân loại crop (Balanced SVM, TrafficSignCNN, ResNet18) được ghép nối tiếp sau cùng một bộ Candidate Generator và Background Gate (kiến trúc 2-Stage), đối sánh trực tiếp với YOLO11n và RT-DETR-L:",
    )
    add_styled_table(
        doc,
        "Bảng 4.1: Cấu hình thực tế và giới hạn của từng công đoạn trong pipeline 2-Stage cổ điển trên clean_v1.",
        ["Công đoạn trong code", "Tham số thiết lập thực tế (src/image_processing.py & Stage 6D)", "Giới hạn trong điều kiện đường phố Việt Nam"],
        [
            ["1. Làm mượt & Ngưỡng màu HSV", "Gaussian Blur 3×3 → chuyển BGR sang HSV → tách mặt nạ 3 kênh màu (Đỏ, Xanh dương, Vàng) từ hsv_thresholds.yaml ước lượng trên tập train.", "Bị nhiễu mạnh bởi bảng hiệu cửa hàng, đèn hậu, băng-rôn trùng màu đỏ/xanh và hiện tượng giảm bão hòa màu dưới nắng gắt."],
            ["2. Hình thái học (Morphology)", "Áp dụng liên tiếp Opening + Closing với kernel hình elip kích thước 3×3 (1 vòng lặp).", "Kernel 3×3 cố định khó dung hòa đồng thời yêu cầu giữ biển rất nhỏ ở xa và lấp kín vùng chữ trắng trên biển lớn ở gần."],
            ["3. Lọc Contour hình học & NMS", "cv2.findContours (RETR_EXTERNAL) → lọc min_side = 12 px, min_contour_area = 18,0, tỷ lệ khung [0,5; 2,0]; tính điểm 0,5×Solidity + 0,5×min(Circularity, 1) → NMS IoU = 0,45.", "Trên 355 ảnh val, bước này sinh 17.667 hộp nhưng chỉ bao phủ được 319/805 biển thật (trần Recall bị khóa ở 39,6%)."],
            ["4. Background Gate & Bộ phân loại", "Gate (Linear SVM trên 32×32 RGB Flatten, ngưỡng quyết định 0,0) giữ lại 1.164 hộp trên tập val để đưa vào Balanced SVM (32×32) / TrafficSignCNN (64×64) / ResNet18 (96×96).", "Dù Gate loại được ~93,4% hộp nền, vẫn còn ~924–1.062 hộp nhiễu lọt qua và mất thêm 79 biển thật (còn tối đa 240 biển thật sau Gate)."],
        ],
        font_size=8.8,
    )
    add_figure(doc, "reports/comparison/08_real_hsv_morph_contour_demo.png", "Hình 4.1: Minh họa trực tiếp 4 bước của Candidate Generator thực tế (Gaussian 3×3 → Mặt nạ HSV → Morphology Ellipse 3×3 → Lọc Contour & NMS) trên ảnh 0104.jpg của clean_v1.", width_in=5.9)

    doc.add_heading("4.2. Gói cải tiến dữ liệu & cấu hình clean_v2_aug (Phân vị Q1/Q2 + Kiểm tra nhãn)", level=2)
    q1_val = aug_meta["q1_f1_mean"]
    q2_val = aug_meta["q2_median_f1_mean"]
    rf_stats = aug_meta["roboflow_filter_stats"]
    add_p(
        doc,
        f"Từ điểm F1 trung bình (f1_mean) của YOLO11n v1 và RT-DETR-L v1 trên tập val, nhóm sử dụng Tứ phân vị dưới (Q1 = {q1_val:.4f}) và Trung vị (Q2 = {q2_val:.4f}) "
        "như một quy tắc heuristic thực nghiệm để phân hoạch 52 lớp thành 3 nhóm ưu tiên (gộp 9 lớp NaN không có mẫu ở val vào Nhóm 1):",
    )
    add_bullet(doc, f"Nhóm 1 — Ưu tiên cao (20 lớp: F1 < {q1_val:.4f} hoặc NaN): ", "Gồm 11 lớp F1 thấp + 9 lớp NaN → thu nhận toàn bộ ảnh hợp lệ từ nguồn bổ sung.")
    add_bullet(doc, f"Nhóm 2 — Ưu tiên trung bình (10 lớp: {q1_val:.4f} ≤ F1 < {q2_val:.4f}): ", "Giới hạn trần bổ sung tối đa 100 bbox/lớp.")
    add_bullet(doc, f"Nhóm 3 — Đạt chuẩn (22 lớp: F1 ≥ {q2_val:.4f}): ", "Không chủ động chọn riêng; tuy nhiên 18 lớp Nhóm 3 vẫn tăng thụ động do xuất hiện chung khung hình (image-level co-occurrence) với các biển Nhóm 1–2.")
    add_p(
        doc,
        f"Quy trình lọc nguồn ảnh ngoài data/raw/roboflow_59 (3.680 ảnh chụp 1920×1080, 58 mã QCVN): chỉ giữ ảnh mà 100% bbox ánh xạ được 1-1 sang 52 lớp và có kích thước quy đổi ≥ 6×6 px tại 640×640 "
        f"(loại {rf_stats.get('skipped_unmapped_or_bad_bbox', 0)} ảnh chứa mã tốc độ gộp P.127 hoặc lớp ngoài danh mục, {rf_stats.get('skipped_empty', 0)} ảnh rỗng, {rf_stats.get('skipped_tier3_only', 0)} ảnh chỉ có Nhóm 3 và {rf_stats.get('skipped_tier2_cap', 0)} ảnh chạm trần Nhóm 2). "
        "Các ảnh hợp lệ được kiểm tra MD5 và pHash 64-bit (ngưỡng Hamming ≤ 8) so với 355 ảnh val (0 trường hợp vi phạm ngưỡng; tuy nhiên cần lưu ý pHash chỉ bắt được ảnh gần trùng khung hình chứ không loại trừ hoàn toàn trường hợp chụp cùng giao lộ ở góc khác). "
        "Với 13 lớp Nhóm 1–2 không có trong roboflow_59, hệ thống sinh tối đa 2× bản sao Offline không lật (biến đổi sáng/mờ chuyển động nhẹ và xoay ≤ ±7°). "
        f"Tập clean_v2_aug hoàn chỉnh gồm {aug_meta['clean_v2_aug_train_images']} ảnh train (+739 ảnh Roboflow, +518 ảnh Offline) và giữ nguyên 355 ảnh val.",
    )
    add_p(
        doc,
        "Kiểm định chất lượng nhãn sau ánh xạ (Manual Sample Audit): Chúng tôi rút mẫu ngẫu nhiên phân tầng 48 bounding boxes từ tập ảnh Roboflow đã nạp vào clean_v2_aug (lưới ảnh đối chứng tại Phụ lục D, Hình D.9) để duyệt thủ công từng hộp. "
        "Kết quả ghi nhận 45/48 hộp (93,8%) khớp chính xác hoàn toàn với biểu tượng lớp đích; 3/48 hộp (6,2%) có nhiễu nhẹ gồm 1 mẫu bị nhòe nặng khó đọc số chiều cao (#16) và 2 lượt mẫu rơi vào biến thể biển cấm rẽ trái có kèm hình phương tiện phụ bên dưới mũi tên (#7). "
        "Ngoài ra, kiểm tra đối chiếu cũng xác nhận mã P.107a (hình ô tô khách) khớp đồng nhất với hình ảnh thực tế của lớp #18 trong clean_v1.",
    )
    doc.add_page_break()

    # ==================== CHƯƠNG 5: THIẾT LẬP THỰC NGHIỆM ====================
    doc.add_heading("CHƯƠNG 5. THIẾT LẬP THỰC NGHIỆM VÀ GIAO THỨC ĐÁNH GIÁ", level=1)
    doc.add_heading("5.1. Bảng tổng hợp siêu tham số huấn luyện", level=2)
    add_p(
        doc,
        "Mọi siêu tham số huấn luyện của 5 mô hình trên clean_v1 và hai bản nâng cấp v2 trên clean_v2_aug được trích xuất trực tiếp từ metadata.json và args.yaml lưu trong kho mã nguồn:",
    )
    add_styled_table(
        doc,
        "Bảng 5.1: Tổng hợp siêu tham số huấn luyện của toàn bộ các mô hình trong nghiên cứu (seed = 42).",
        ["Mô hình (Phiên bản)", "Đầu vào", "Epochs (Best)", "Batch", "Optimizer & LR khởi tạo", "Scheduler / Regularization", "Augmentation chính"],
        [
            ["Background Gate\n(clean_v1)", "32×32 RGB\n(3.072 chiều)", "max_iter=1000\n(tol=1e-3)", "Toàn tập", "SGD Linear SVM\n(hinge, alpha=1e-4)", "L2 penalty;\nclass_weight='balanced'", "Không augment"],
            ["Balanced SVM\n(clean_v1)", "32×32 RGB\n(3.072 chiều)", "Hội tụ QP", "Toàn tập", "RBF-SVM (C=1,0;\ngamma='scale')", "OVR decision;\nclass_weight='balanced'", "Không augment"],
            ["TrafficSignCNN\n(clean_v1)", "64×64 RGB", "30 (ep 29)", "64", "AdamW\nlr = 1,5e-3", "CosineAnnealing (1e-5);\nwd=1e-4; smooth=0,05", "Xoay/sáng nhẹ;\nfliplr = False"],
            ["ResNet18\n(clean_v1)", "96×96 RGB\n(ImageNet1K)", "15 (ep 6)", "64", "AdamW (backbone 3e-4;\nhead 1,5e-3)", "CosineAnnealing (1e-6);\nwd=1e-4; smooth=0,05", "Xoay/sáng nhẹ;\nfliplr = False"],
            ["YOLO11n v1\n(clean_v1)", "imgsz = 640", "50 → dừng sớm\n47 (ep 37)", "Auto (-1)\nTrên T4", "auto → AdamW\n(peak lr ≈ 1,70e-4)", "Linear decay (lrf=0,01);\nwd=5e-4; patience=10", "Mosaic=1,0; scale=0,5;\nhsv_s=0,7; fliplr=0,5"],
            ["YOLO11n v2\n(clean_v2_aug)", "imgsz = 640", "80 → dừng sớm\n70 (ep 55*)", "16", "auto → AdamW\n(peak lr ≈ 1,74e-4)", "Linear decay (lrf=0,01);\nwd=5e-4; patience=15", "Mosaic=0,8; scale=0,4;\ndeg=5,0; fliplr=0,0"],
            ["RT-DETR-L v1\n(clean_v1)", "imgsz = 640", "50 (ep 40)", "16", "auto → AdamW\n(peak lr ≈ 1,71e-4)", "Linear decay (lrf=0,01);\nwd=5e-4; patience=10", "Mosaic=1,0; scale=0,5;\nhsv_s=0,7; fliplr=0,5"],
            ["RT-DETR-L v2\n(clean_v2_aug)", "imgsz = 640", "50 → dừng sớm\n28 (ep 18*)", "16", "auto → AdamW\n(peak lr ≈ 1,72e-4)", "Linear decay (lrf=0,01);\nwd=5e-4; patience=10", "Mosaic=1,0; scale=0,5;\nhsv_s=0,7; fliplr=0,0"],
        ],
        font_size=8.3,
    )
    add_p(
        doc,
        "*Ghi chú Bảng 5.1: Với YOLO11n v2, best.pt được lưu tại epoch 55 theo chỉ số fitness tổng hợp của Ultralytics (mAP@50 = 82,94%, mAP@50-95 = 61,68%), trong khi mAP@50 đơn lẻ đạt cực đại 83,13% tại epoch 56. Tương tự, với RT-DETR-L v2, best.pt lưu tại epoch 18 (mAP@50 = 87,44%, mAP@50-95 = 67,88%) còn mAP@50 cực đại đạt 87,48% tại epoch 16.",
    )

    doc.add_heading("5.2. Giao thức đo tốc độ suy luận (FPS) và giới hạn dùng lại tập Validation", level=2)
    add_styled_table(
        doc,
        "Bảng 5.2: Giao thức chuẩn hóa đo thời gian suy luận và FPS End-to-End trên CPU.",
        ["Thông số giao thức", "Thiết lập đo đạc thực tế (scripts/comparison/compare_all_models.py)"],
        [
            ["Vi xử lý (CPU) & Môi trường", "AMD Ryzen 5 3600 6-Core Processor (6 nhân / 12 luồng), PyTorch CPU (không dùng GPU/TensorRT/ONNX)"],
            ["Tập ảnh đo & Batch size", "Toàn bộ 355 ảnh clean_v1/val (độ phân giải gốc 960×540 trên đĩa), chạy tuần tự từng ảnh (batch = 1)"],
            ["Kích thước suy luận nội bộ", "YOLO11n và RT-DETR-L chạy ở imgsz = 640 (conf = 0,25, iou = 0,45); nhánh 2-Stage quét trên khung 960×540"],
            ["Khởi động trước (Warm-up)", "Có: thực hiện 1 lượt predict khởi động trên ảnh đầu tiên trước khi bấm giờ để loại chi phí cấp phát bộ nhớ đầu"],
            ["Phạm vi bấm giờ (Wall-clock)", "Đo toàn trình từ lúc đọc ảnh từ đĩa (cv2.imread), tiền xử lý, suy luận mô hình đến hết hậu xử lý / NMS"],
        ],
        font_size=9.0,
    )
    add_callout(
        doc,
        "Cảnh báo phương pháp luận — Vấn đề tái sử dụng tập Validation (Validation Reuse):",
        "Trong suốt dự án, tập val 355 ảnh được sử dụng nhiều lần cho các quyết định thiết kế: (1) chọn cấu hình HPO cho RT-DETR-L, (2) tính phân vị Q1/Q2 chọn lớp tăng cường cho clean_v2_aug, (3) khảo sát độ nhạy ngưỡng conf (0,25 / 0,35 / 0,45) ở Mục 7.2, và (4) báo cáo điểm số đối sánh v1 vs v2. "
        "Việc dùng lại tập val tạo ra nguy cơ thiên lệch lạc quan sau lựa chọn (post-selection optimism). Do đó, mọi cải thiện ở v2 và mọi phép chỉnh ngưỡng conf chỉ được xem là kết quả kiểm định nội bộ, chưa thay thế được tập test độc lập.",
        fill_hex="FEF3C7",
    )
    doc.add_page_break()

    # ==================== CHƯƠNG 6: KẾT QUẢ THỰC NGHIỆM (GỌN ~7 HÌNH CHÍNH) ====================
    doc.add_heading("CHƯƠNG 6. KẾT QUẢ THỰC NGHIỆM", level=1)
    doc.add_heading("6.1. Kết quả bài toán Phân loại ảnh Crop (802 mẫu validation)", level=2)
    add_p(
        doc,
        "Trên 802 mẫu ảnh crop của clean_v1 (43 lớp có mặt), việc chuyển từ biểu diễn phẳng 32×32 RGB Flatten + SVM sang các kiến trúc tích chập sâu cải thiện rõ rệt cả độ chính xác lẫn tốc độ suy luận: "
        "SVM Baseline (không cân bằng trọng số) đạt 68,58% Accuracy (Macro-F1 = 57,31%); Balanced SVM đạt 70,57% Accuracy (Macro-F1 = 68,45%, 114,2 crops/s); "
        "TrafficSignCNN tự huấn luyện từ đầu đạt 91,27% Accuracy (Macro-F1 = 87,58%, nhanh nhất với 726,8 crops/s); và ResNet18 tiền huấn luyện ImageNet đạt cao nhất với 97,13% Accuracy (Macro-F1 = 92,15%, 252,3 crops/s). "
        "Các đường cong huấn luyện và ma trận nhầm lẫn chi tiết được lưu tại Phụ lục D (Hình D.1–D.5).",
    )
    add_figure(doc, "reports/comparison/01_crop_classification_comparison.png", "Hình 6.1: Đối sánh 4 cấu hình phân loại ảnh crop trên 802 mẫu validation (trái) và phân rã theo tần suất mẫu huấn luyện (phải).", width_in=5.8)

    doc.add_heading("6.2. Kết quả đối sánh 5 mô hình End-to-End trên tập chuẩn clean_v1", level=2)
    rows_5 = []
    for _, r in summary_df.iterrows():
        crop_acc = f"{r['crop_accuracy']*100:.2f}%" if pd.notna(r["crop_accuracy"]) else "—"
        map50 = f"{r['ultralytics_map50']*100:.2f}%" if pd.notna(r["ultralytics_map50"]) else "—"
        rows_5.append([
            r["short_name"].replace(" Crop Classification + CandGen/Gate E2E", ""),
            crop_acc,
            f"{int(r['e2e_tp'])} / {int(r['e2e_fp'])} / {int(r['e2e_fn'])}",
            f"{r['e2e_precision_micro']*100:.2f}%",
            f"{r['e2e_recall_micro']*100:.2f}%",
            f"{r['e2e_f1_micro']*100:.2f}%",
            f"{r['e2e_f1_macro']*100:.2f}%",
            map50,
            f"{r['fps_cpu']:.2f}",
            f"{r['size_mb']:.2f} MB",
        ])
    add_styled_table(
        doc,
        "Bảng 6.1: Tổng hợp kết quả đối sánh 5 mô hình trên tập chuẩn clean_v1 (355 ảnh val, 805 GT boxes, IoU ≥ 0,5).",
        ["Mô hình", "Crop Acc", "TP/FP/FN", "Micro-P", "Micro-R", "Micro-F1", "Macro-F1", "mAP@50", "CPU FPS", "Size"],
        rows_5,
        font_size=8.7,
    )
    add_figure(doc, "reports/comparison/09_full_val355_candidate_gate_funnel.png", "Hình 6.2: Phễu lọc ứng viên và nút thắt Recall thực tế trên toàn bộ 355 ảnh clean_v1/val (17.667 hộp = 319 dương + 17.177 âm + 171 vùng biên).", width_in=5.8)
    add_figure(doc, "models/rtdetr/clean_v1/rtdetr_l/hpo_comparison.png", "Hình 6.3: Kết quả 3 cấu hình thử nghiệm HPO (10 epochs) của RT-DETR-L trên clean_v1.", width_in=5.4)
    add_figure(doc, "reports/comparison/02_e2e_detection_comparison.png", "Hình 6.4: Đối sánh trực quan các chỉ số phát hiện End-to-End của 5 mô hình trên clean_v1.", width_in=5.7)
    add_figure(doc, "reports/comparison/03_speed_size_cost_tradeoff.png", "Hình 6.5: Tương quan đánh đổi giữa tốc độ suy luận CPU (Ryzen 5 3600), thời gian huấn luyện, dung lượng và Micro-F1.", width_in=5.7)
    add_figure(doc, "reports/comparison/04_per_class_f1_comparison.png", "Hình 6.6: Đối sánh F1-score End-to-End trên 16 lớp tiêu biểu (nhóm phổ biến và nhóm ít mẫu; bảng đủ 52 lớp xem tại Phụ lục B).", width_in=5.7)

    doc.add_heading("6.3. Kết quả gói cải tiến clean_v2_aug và Khoảng tin cậy Bootstrap 95%", level=2)
    mc_025 = multi_conf_df[multi_conf_df["conf"] == 0.25].set_index("model")
    # Reconciled checkpoint mAP50 (best.pt) & peak epoch mAP50
    map_info = {
        "YOLO11n (clean_v1)": ("79,83%", "59,17%"),
        "YOLO11n (clean_v2_aug)": ("82,94% (peak 83,13%)", "61,68%"),
        "RT-DETR-L (clean_v1)": ("84,85%", "66,02%"),
        "RT-DETR-L (clean_v2_aug)": ("87,44% (peak 87,48%)", "67,88%"),
    }
    rows_v12 = []
    for m_key in ["YOLO11n (clean_v1)", "YOLO11n (clean_v2_aug)", "RT-DETR-L (clean_v1)", "RT-DETR-L (clean_v2_aug)"]:
        r = mc_025.loc[m_key]
        ci_str = f"{r['f1_micro']*100:.2f}%\n[{r['f1_micro_ci95_low']*100:.2f}; {r['f1_micro_ci95_high']*100:.2f}]"
        m50_s, m95_s = map_info[m_key]
        rows_v12.append([
            m_key,
            f"{int(r['tp'])} / {int(r['fp'])} / {int(r['fn'])}",
            f"{r['precision_micro']*100:.2f}%",
            f"{r['recall_micro']*100:.2f}%",
            ci_str,
            f"{r['f1_macro']*100:.2f}%",
            m50_s,
            m95_s,
        ])
    add_styled_table(
        doc,
        "Bảng 6.2: Đối sánh trước (clean_v1) và sau gói cải tiến (clean_v2_aug) tại conf = 0,25 kèm khoảng tin cậy Bootstrap 95% (2.000 lần lấy mẫu cấp độ ảnh).",
        ["Mô hình (conf=0,25)", "TP / FP / FN", "Micro-P", "Micro-R", "Micro-F1 [CI 95%]", "Macro-F1", "mAP@50 (best.pt)", "mAP@50-95"],
        rows_v12,
        font_size=8.6,
    )
    yolo_d = ci_summary["yolo_v2_minus_v1_micro_f1_pp"]
    rt_d = ci_summary["rtdetr_v2_minus_v1_micro_f1_pp"]
    add_p(
        doc,
        f"Kiểm định độ bất định theo cặp (paired image-level bootstrap, B = 2.000): "
        f"(1) Với YOLO11n, mức tăng Micro-F1 từ 73,99% lên 82,69% có trung bình +{yolo_d['mean_pp']:.2f} điểm % với CI 95% [{yolo_d['ci95_low_pp']:+.2f}; {yolo_d['ci95_high_pp']:+.2f}] điểm % (nằm hoàn toàn trên 0, có ý nghĩa thống kê trên tập val); "
        f"(2) Với RT-DETR-L tại conf = 0,25, mức chênh lệch Micro-F1 từ 76,32% xuống 75,69% có trung bình {rt_d['mean_pp']:+.2f} điểm % với CI 95% [{rt_d['ci95_low_pp']:+.2f}; {rt_d['ci95_high_pp']:+.2f}] điểm % (chứa giá trị 0, tức không có sự khác biệt có ý nghĩa thống kê về Micro-F1 ở ngưỡng 0,25 dù mAP@50 tăng từ 84,85% lên 87,44%). "
        "Các đường cong huấn luyện, đường cong PR và ma trận nhầm lẫn của bản v2 được trình bày tại Phụ lục D (Hình D.6–D.8).",
    )
    add_figure(doc, "reports/comparison/05_clean_v1_vs_v2_aug_comparison.png", "Hình 6.7: Đối sánh các chỉ số tổng thể trước (clean_v1) và sau gói cải tiến (clean_v2_aug) trên cùng 355 ảnh val.", width_in=5.7)
    doc.add_page_break()

    # ==================== CHƯƠNG 7: PHÂN TÍCH CHUYÊN SÂU & THẢO LUẬN ====================
    doc.add_heading("CHƯƠNG 7. PHÂN TÍCH CHUYÊN SÂU, THẢO LUẬN VÀ HẠN CHẾ", level=1)
    doc.add_heading("7.1. Nút thắt 2-Stage cổ điển và phân tích đa biến của HPO trên RT-DETR-L", level=2)
    add_p(
        doc,
        "Dữ liệu kiểm định của Background Gate (Hình 6.2) giải thích đầy đủ vì sao nhánh 2-Stage bị chặn dưới 24% Micro-F1 dù thời gian huấn luyện bộ phân loại SVM rất nhanh (15,75 giây cho riêng bộ phân loại 52 lớp; tổng cộng khoảng 46,2 giây nếu tính cả bước khớp Background Gate trên CPU). "
        "Cụ thể, trên 355 ảnh val (805 GT), Candidate Generator sinh ra tổng cộng 17.667 hộp đề xuất, bao gồm đúng 319 hộp khớp biển thật (IoU ≥ 0,5), 17.177 hộp nền âm (IoU < 0,3) và 171 hộp nằm ở vùng biên lửng (0,3 ≤ IoU ≤ 0,5, bị bỏ qua khi gán nhãn nhị phân cho Gate; tổng 319 + 17.177 + 171 = 17.667). "
        "Như vậy, ngay trước khi phân loại, 60,4% số biển thật (486/805) đã bị mất. Sau khi Gate lọc 17.667 hộp xuống còn 1.164 hộp, chỉ còn 240 biển thật đi vào Classifier; ResNet18 nhận đúng tới 235/240 biển này (~97,9%) nhưng không thể khôi phục số biển đã mất ở bước đề xuất vùng.",
    )
    add_p(
        doc,
        "Về kết quả HPO 10 epochs của RT-DETR-L (Hình 6.3: trial_1 đạt 75,20% mAP@50, trial_3 đạt 20,64%, trial_2 đạt 8,43%), đối chiếu trực tiếp tệp args.yaml và cột tốc độ học thực tế trong results.csv cho thấy ba cấu hình khác nhau đồng thời trên nhiều biến chứ không chỉ tốc độ học cơ sở lr0: "
        "(1) trial_1 dùng chế độ optimizer='auto' (Ultralytics tự khởi tạo AdamW với tốc độ học đồng đều ~1,43e-4 trên cả 3 nhóm tham số, cos_lr=False, fliplr=0,5, degrees=0,0, hsv_s=0,7, scale=0,5); "
        "(2) trial_2 (lr0=1e-4, weight_decay=1e-4, degrees=5,0) và trial_3 (lr0=2,5e-4, weight_decay=5e-4, degrees=8,0, hsv_s=0,5, scale=0,4) đều truyền tường minh optimizer='AdamW' kèm cos_lr=True và fliplr=0,0. "
        "Đáng chú ý, nhật ký results.csv ghi nhận khi chỉ định tường minh optimizer='AdamW', tham số mặc định warmup_bias_lr = 0,1 đẩy tốc độ học của nhóm tham số bias (lr/pg2) ở epoch 1 vọt lên ~0,067 (gấp ~470 lần nhóm trọng số chính), trong khi chế độ 'auto' giữ lr/pg2 ở mức ~5,9e-5. "
        "Giả thuyết hợp lý nhất là sự kết hợp giữa xung đột tốc độ học warmup trên nhóm bias của decoder Transformer cùng các biến đổi hình học (degrees 5°–8°) và lịch giảm cos_lr trong ngân sách ngắn 10 epochs đã làm trial_2 và trial_3 hội tụ chậm/kém ổn định hơn hẳn trial_1. Vì nhiều biến thay đổi cùng lúc, kết quả HPO này chỉ dùng để chọn cấu hình khởi chạy ổn định nhất, không dùng để kết luận tác động riêng rẽ của từng siêu tham số.",
    )

    doc.add_heading("7.2. Phân tích theo kích thước Bbox và khảo sát công bằng đa ngưỡng Confidence", level=2)
    rows_sz = [
        [
            r["model"],
            r["size_tier"],
            int(r["gt_count"]),
            f"{int(r['tp'])} / {int(r['fp'])} / {int(r['fn'])}",
            f"{r['precision']*100:.2f}%",
            f"{r['recall']*100:.2f}%",
            f"{r['f1']*100:.2f}%",
        ]
        for _, r in size_df.iterrows()
    ]
    add_styled_table(
        doc,
        "Bảng 7.1: Phân rã hiệu năng phát hiện theo 3 nhóm kích thước Bbox trên 355 ảnh val (conf = 0,25).",
        ["Mô hình (conf=0,25)", "Nhóm kích thước", "GT", "TP / FP / FN", "Precision", "Recall", "F1-score"],
        rows_sz,
        font_size=8.9,
    )
    add_figure(doc, "reports/comparison/06_bbox_size_and_tier_gain.png", "Hình 7.1: Recall theo 3 nhóm kích thước Bbox (trái) và Top 10 lớp cải thiện F1 lớn nhất trên YOLO11n (phải).", width_in=5.8)
    add_p(
        doc,
        "Để tránh thiên vị khi trước đó chỉ khảo sát tăng ngưỡng conf cho riêng RT-DETR-L v2, Bảng 7.2 dưới đây đo đồng nhất cả 4 phiên bản detector tại cùng 3 mức ngưỡng conf = 0,25 / 0,35 / 0,45:",
    )
    mc_rows = [
        [
            r["model"],
            f"{r['conf']:.2f}",
            f"{int(r['tp'])} / {int(r['fp'])} / {int(r['fn'])}",
            f"{r['precision_micro']*100:.2f}%",
            f"{r['recall_micro']*100:.2f}%",
            f"{r['f1_micro']*100:.2f}% [{r['f1_micro_ci95_low']*100:.1f}; {r['f1_micro_ci95_high']*100:.1f}]",
            f"{r['f1_macro']*100:.2f}%",
        ]
        for _, r in multi_conf_df.iterrows()
    ]
    add_styled_table(
        doc,
        "Bảng 7.2: Đối sánh công bằng cả 4 phiên bản detector tại 3 ngưỡng tin cậy (conf = 0,25 / 0,35 / 0,45) trên 355 ảnh val.",
        ["Mô hình", "Ngưỡng conf", "TP / FP / FN", "Micro-P", "Micro-R", "Micro-F1 [CI 95%]", "Macro-F1"],
        mc_rows,
        font_size=8.6,
    )
    add_p(
        doc,
        "Đối sánh đồng nhất ở cả 3 mức ngưỡng cho thấy bức tranh khách quan hơn nhiều: "
        "(1) YOLO11n v2 duy trì Micro-F1 cao và rất ổn định quanh mức 82,69%–83,00% trên cả ba ngưỡng, vượt hơn cả RT-DETR-L v1 và v2 về Micro-F1 do kiểm soát số lượng FP rất tốt (chỉ 106–154 FP); "
        "(2) Khi nâng ngưỡng lên 0,45, cả RT-DETR-L v1 (81,41%) lẫn RT-DETR-L v2 (80,73%) đều tăng mạnh Micro-F1 nhờ cắt bớt các truy vấn điểm thấp, trong đó bản v2 luôn ưu thế hơn bản v1 về số biển thật bắt được (TP: 731 so với 703 tại conf = 0,45) nhưng đánh đổi bằng lượng FP cao hơn (275 so với 219).",
    )

    doc.add_heading("7.3. Phân tích Top cặp nhầm lẫn và giới hạn kết luận về fliplr = 0,0", level=2)
    rows_cf = []
    for m_name in ["YOLO11n (clean_v1)", "YOLO11n (clean_v2_aug)", "RT-DETR-L (clean_v1)", "RT-DETR-L (clean_v2_aug)"]:
        sub = conf_pairs_df[conf_pairs_df["model"] == m_name].head(5)
        for _, r in sub.iterrows():
            rows_cf.append([
                m_name,
                f"#{int(r['gt_class_id'])} {r['gt_name_vi']}",
                f"#{int(r['pred_class_id'])} {r['pred_name_vi']}",
                int(r["count"]),
            ])
    add_styled_table(
        doc,
        "Bảng 7.3: Top 5 cặp gán nhầm nhãn (IoU ≥ 0,5 với GT nhưng sai class_id) của từng phiên bản detector.",
        ["Mô hình", "Nhãn thực tế (GT)", "Nhãn đoán nhầm", "Số lần"],
        rows_cf,
        font_size=8.8,
    )
    add_p(
        doc,
        "Mặc dù trên YOLO11n v2 cặp nhầm '#13 Đi chậm → #6 Chỗ ngoặt trái' giảm mạnh từ 21 xuống 1 lần, không thể quy kết kết quả này riêng cho việc tắt fliplr = 0,0 vì cả hai lớp đều nhận thêm lượng lớn ảnh Full HD từ roboflow_59. "
        "Thực tế trên RT-DETR-L v2, cặp nhầm đối xứng '#32 Cấm rẽ phải → #7 Cấm rẽ trái' còn tăng từ 13 lên 16 lần ở conf = 0,25. Vì vậy, fliplr = 0,0 chỉ được khẳng định là thiết lập đúng về ngữ nghĩa biển báo, không phải bằng chứng nhân quả đơn lẻ.",
    )

    doc.add_heading("7.4. Đối sánh định tính trên cùng khung hình kiểm định", level=2)
    add_figure(doc, "reports/comparison/10_qualitative_val_comparison_same_scenes.png", "Hình 7.2: Đối sánh định tính Ground Truth, YOLO11n v2 và RT-DETR-L v2 trên cùng 3 khung hình val độc lập (0184.jpg, 0592.jpg, 0607.jpg; kích thước đồng nhất 960×540).", width_in=5.9)
    add_p(
        doc,
        "Hình 7.2 minh họa trực quan đúng quy luật định lượng ở Bảng 7.1–7.2: ở hàng 2 (0592.jpg), YOLO11n v2 dự đoán gọn đúng 5 hộp cho 5 biển báo, trong khi RT-DETR-L v2 ở conf = 0,25 sinh 9 hộp (có các hộp phụ điểm thấp đè lên biển 2,0m và 40); "
        "ngược lại ở hàng 3 (0607.jpg, các biển rất nhỏ ở xa trên cầu vượt), RT-DETR-L v2 bắt đủ cả 4/4 biển trong khi YOLO11n v2 bỏ sót 1 biển nhỏ.",
    )

    doc.add_heading("7.5. Tổng hợp các hạn chế của nghiên cứu (Limitations)", level=2)
    add_bullet(doc, "1) Thiếu tập Test độc lập hoàn toàn: ", "Tập val 355 ảnh đã được dùng lại để chọn HPO, xác định phân vị Q1/Q2 và khảo sát ngưỡng conf, nên các con số ở v2 có rủi ro thiên lệch lạc quan.")
    add_bullet(doc, "2) Biến nhiễu trộn lẫn (Confounded Changes) giữa v1 và v2: ", "Bản v2 thay đổi đồng thời dữ liệu (+Roboflow, +Offline), phép lật (fliplr 0,5 → 0,0) và số epoch tối đa trên YOLO (50 → 80) mà chưa có bảng ablation tách từng yếu tố.")
    add_bullet(doc, "3) Độ nhiễu của ước lượng Q1/Q2 trên các lớp ít mẫu: ", "Nhiều lớp trên tập val chỉ có 1–3 GT boxes nên điểm F1 theo lớp có phương sai rất cao, khiến phân nhóm Q1/Q2 chỉ mang tính chất heuristic thực nghiệm.")
    add_bullet(doc, "4) Giới hạn của lọc rò rỉ pHash và nhiễu nhãn ngoại lai: ", "Ngưỡng pHash Hamming ≤ 8 chỉ chặn được ảnh gần trùng khung hình, không phát hiện được ảnh chụp cùng giao lộ từ góc hoặc khoảng cách khác; kiểm tra mẫu thủ công 48 hộp Roboflow cũng ghi nhận khoảng 6,2% mẫu nhòe hoặc rơi vào biến thể phương tiện phụ.")
    add_bullet(doc, "5) Đơn lần huấn luyện (Single-seed Run): ", "Mỗi mô hình chỉ huấn luyện một lần với seed = 42; dù đã dùng Bootstrap 95% trên tập đánh giá, phương sai do khởi tạo ngẫu nhiên quá trình huấn luyện chưa được đo qua nhiều seed.")
    add_bullet(doc, "6) Giới hạn danh mục 52 lớp và đánh giá bộ lọc video: ", "Các biển ngoài 52 lớp như chỉ dẫn người đi bộ vuông xanh (I.423a/b) hay Cấm ô tô rẽ trái (P.103c) chưa được hỗ trợ; bộ lọc xác nhận thời gian ≥ 5 frame trên video mới được kiểm chứng định tính trên clip thử nghiệm.")
    doc.add_page_break()

    # ==================== CHƯƠNG 8: TRIỂN KHAI HỆ THỐNG ====================
    doc.add_heading("CHƯƠNG 8. TRIỂN KHAI HỆ THỐNG VIDEO VÀ ỨNG DỤNG WEB", level=1)
    add_p(
        doc,
        "Hệ thống ứng dụng được đóng gói tại src/video/pipeline.py (TrafficSignPipeline), src/video/annotator.py và app/streamlit_app.py:",
    )
    add_bullet(doc, "Hỗ trợ đa mô hình & Hiển thị tiếng Việt: ", "Cho phép chuyển đổi trực tiếp giữa YOLO11n (v2/v1) và RT-DETR-L (v2/v1), vẽ nhãn Unicode tiếng Việt qua Pillow TrueType Font có bộ nhớ đệm LRU.")
    add_bullet(doc, "Theo dõi đối tượng ByteTrack & Class-Agnostic NMS: ", "Tích hợp ByteTrack [6] để gán mã định danh (track_id) và đếm biển duy nhất trên video (tự động khởi tạo lại trạng thái predictor giữa các video độc lập), kết hợp tùy chọn Class-Agnostic NMS để lọc các hộp dự đoán chồng lấn khác nhãn.")
    add_bullet(doc, "Bộ lọc xác nhận thời gian (Temporal Confirmation): ", "Cơ chế lọc 2-pass cho phép loại bỏ các đợt phát hiện chớp nhoáng dưới N khung hình liên tiếp (mặc định N = 5) trước khi xuất video H.264 (yuv420p qua imageio-ffmpeg), kỳ vọng giảm hiện tượng lóe nhãn giả trên bảng hiệu bị nhòe.")
    add_bullet(doc, "Giao diện Web Streamlit 4 Tab: ", "Gồm Nhận diện Ảnh (tải tệp hoặc dán ảnh từ Clipboard qua ImageGrab, lưu trạng thái trong session_state), Nhận diện Video (tải MP4 & Log CSV), Camera trực tiếp và Đối sánh mô hình.")

    # ==================== CHƯƠNG 9: KẾT LUẬN & TÀI LIỆU THAM KHẢO ====================
    doc.add_heading("CHƯƠNG 9. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", level=1)
    add_p(
        doc,
        "Báo cáo đã trình bày trọn vẹn quy trình nghiên cứu và phát triển hệ thống nhận diện 52 lớp biển báo giao thông Việt Nam: từ chuẩn hóa dữ liệu chống rò rỉ cụm frame (clean_v1), "
        "làm rõ giới hạn trần Recall 39,6% của bộ đề xuất vùng cổ điển trong kiến trúc 2-Stage, đối sánh thực nghiệm 5 mô hình để chuyển sang End-to-End Object Detection, "
        "đến đánh giá khách quan gói cải tiến dữ liệu clean_v2_aug kèm khoảng tin cậy Bootstrap 95% và triển khai thành công ứng dụng Web thực tế. "
        "Trên cấu hình CPU phổ thông (Ryzen 5 3600), YOLO11n v2 là lựa chọn phù hợp nhất về cân bằng tốc độ – độ chính xác (Micro-F1 82,69%–83,00%, ~19 FPS, 5,26 MB), trong khi RT-DETR-L v2 phù hợp cho kịch bản xử lý ngoại tuyến ưu tiên độ phủ biển nhỏ ở xa (Recall 90,81%–93,79%, mAP@50 đạt 87,44%).",
    )
    add_bullet(doc, "Hướng phát triển 1 — Xây dựng tập Test thực địa độc lập: ", "Thu thập và gán nhãn mới bộ ảnh/video đường phố Việt Nam hoàn toàn tách biệt để đánh giá không chệch các mô hình v2 và bộ lọc thời gian trên video.")
    add_bullet(doc, "Hướng phát triển 2 — Ablation đa nhân tố & Đa seed: ", "Tách riêng tác động của nguồn ảnh Roboflow, ảnh Offline, fliplr = 0,0 và số epochs qua nhiều random seeds.")
    add_bullet(doc, "Hướng phát triển 3 — Mở rộng taxonomy & Tối ưu hóa suy luận: ", "Bổ sung các lớp biển báo phổ biến còn thiếu (I.423a/b, P.103c) và xuất mô hình sang ONNX Runtime / TensorRT INT8.")

    doc.add_heading("TÀI LIỆU THAM KHẢO", level=1)
    refs = [
        "[1] J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, \"Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition,\" Neural Networks, vol. 32, pp. 323–332, 2012.",
        "[2] C. Cortes and V. Vapnik, \"Support-vector networks,\" Machine Learning, vol. 20, no. 3, pp. 273–297, 1995.",
        "[3] Z. Zhu, D. Liang, S. Zhang, X. Huang, B. Li, and S. Hu, \"Traffic-sign detection and classification in the wild,\" in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2016, pp. 2110–2118.",
        "[4] G. Jocher, J. Qiu, and A. Chaurasia, \"Ultralytics YOLO11,\" GitHub repository, 2024. [Online]. Available: https://github.com/ultralytics/ultralytics",
        "[5] Y. Zhao et al., \"DETRs beat YOLOs on real-time object detection,\" in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2024, pp. 16965–16974.",
        "[6] Y. Zhang et al., \"ByteTrack: Multi-object tracking by associating every detection box,\" in Proc. European Conf. Computer Vision (ECCV), 2022, pp. 1–21.",
        "[7] K. He, X. Zhang, S. Ren, and J. Sun, \"Deep residual learning for image recognition,\" in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770–778.",
        "[8] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall/CRC, 1993.",
        "[9] Bộ Giao thông Vận tải, QCVN 41:2019/BGTVT — Quy chuẩn kỹ thuật quốc gia về báo hiệu đường bộ, Hà Nội, Việt Nam, 2019.",
    ]
    for ref in refs:
        add_p(doc, ref, space_after=4)

    # ==================== PHỤ LỤC A ====================
    doc.add_page_break()
    doc.add_heading("PHỤ LỤC A. THỐNG KÊ TĂNG CƯỜNG DỮ LIỆU 52 LỚP (CLEAN_V1 → CLEAN_V2_AUG)", level=1)
    add_p(doc, "Ghi chú: 18 lớp thuộc Nhóm 3 tăng số lượng bbox một cách thụ động do xuất hiện chung khung hình (image-level co-occurrence) với các biển thuộc Nhóm 1 hoặc Nhóm 2.")
    app_rows = [
        [
            int(r["class_id"]),
            r["name_vi"],
            r["tier"].replace("_", " "),
            f"{r['f1_mean']:.3f}" if pd.notna(r["f1_mean"]) else "N/A",
            int(r["clean_v1_train_boxes"]),
            int(r["roboflow_added_boxes"]),
            int(r["offline_aug_boxes"]),
            int(r["clean_v2_aug_train_boxes"]),
            int(r["val_boxes_fixed"]),
        ]
        for _, r in aug_summary_df.iterrows()
    ]
    add_styled_table(
        doc,
        "Bảng A.1: Phân nhóm Q1/Q2 và thống kê chi tiết số lượng bounding boxes huấn luyện của 52 lớp.",
        ["ID", "Tên biển báo", "Nhóm", "F1 mean", "v1 Train", "+RF", "+Off", "v2 Train", "Val cố định"],
        app_rows,
        font_size=8.1,
    )

    # ==================== PHỤ LỤC B ====================
    doc.add_page_break()
    doc.add_heading("PHỤ LỤC B. KẾT QUẢ F1 TỪNG LỚP (YOLO11N & RT-DETR-L: V1 VS V2)", level=1)
    add_p(doc, "Đánh giá trên 355 ảnh val cố định (conf = 0,25, IoU ≥ 0,5). Các lớp có GT Val = 1–3 có phương sai ước lượng lớn; 9 lớp GT Val = 0 ghi N/A.")
    merged_pc = (
        y_v1_df[["class_id", "name_vi", "gt_count", "f1"]]
        .merge(y_v2_df[["class_id", "f1"]], on="class_id", suffixes=("_yv1", "_yv2"))
        .merge(r_v1_df[["class_id", "f1"]], on="class_id")
        .merge(r_v2_df[["class_id", "f1"]], on="class_id", suffixes=("_rv1", "_rv2"))
    )

    def _fmt(v) -> str:
        if pd.isna(v) or str(v).strip() == "N/A":
            return "N/A"
        return f"{float(v)*100:.1f}%"

    pc_rows = [
        [int(r["class_id"]), r["name_vi"], int(r["gt_count"]), _fmt(r["f1_yv1"]), _fmt(r["f1_yv2"]), _fmt(r["f1_rv1"]), _fmt(r["f1_rv2"])]
        for _, r in merged_pc.iterrows()
    ]
    add_styled_table(
        doc,
        "Bảng B.1: Đối chiếu điểm F1 theo từng lớp của 4 phiên bản detector tại ngưỡng conf = 0,25.",
        ["ID", "Tên biển báo", "GT Val", "YOLO v1 F1", "YOLO v2 F1", "RT-DETR v1 F1", "RT-DETR v2 F1"],
        pc_rows,
        font_size=8.1,
    )

    # ==================== PHỤ LỤC C: THÍ NGHIỆM THĂM DÒ GIAI ĐOẠN ĐẦU ====================
    doc.add_page_break()
    doc.add_heading("PHỤ LỤC C. KẾT QUẢ THĂM DÒ TIỀN XỬ LÝ GIAI ĐOẠN ĐẦU (STAGE 2–3)", level=1)
    add_p(
        doc,
        "Phụ lục này lưu trữ thí nghiệm thăm dò tiền xử lý ở Stage 2 (trước khi thiết lập tập dữ liệu chống rò rỉ clean_v1 và trước khi chuyển sang biểu diễn 32×32 RGB Flatten). "
        "Lưu ý quan trọng khi đọc số liệu: thí nghiệm dưới đây chạy trên phép chia dữ liệu sơ bộ ban đầu (5.903 mẫu train / 1.005 mẫu val) với bộ phân loại HOG 64×64 + LinearSVC, "
        "do đó mức Accuracy ~91% phản ánh tập chia cũ chưa khử triệt để tương quan cụm frame và hoàn toàn không thể so sánh trực tiếp với mức 70,57% của Balanced RBF-SVM trên tập sạch clean_v1. "
        "Kết quả thăm dò này chỉ có giá trị định hướng: việc áp dụng CLAHE kênh L hoặc Histogram Equalization lên toàn bộ ảnh crop làm giảm Accuracy của HOG + LinearSVC (-2,78 đến -3,18 điểm %), "
        "vì vậy nhóm không đưa CLAHE/HistEq vào nhánh phân loại crop (trong khi phép làm mượt Gaussian 3×3 vẫn được giữ ở đầu Candidate Generator trước bước lọc màu HSV).",
    )
    ab_rows = [
        [
            r["variant"],
            f"{float(r['accuracy'])*100:.2f}%",
            f"{float(r['macro_f1'])*100:.2f}%",
            f"{float(r['hog_extraction_seconds']):.2f} s",
            f"{float(r['training_seconds']):.2f} s",
        ]
        for _, r in ablation_df.iterrows()
    ]
    add_styled_table(
        doc,
        "Bảng C.1: Kết quả ablation các biến thể tiền xử lý trên tập chia sơ bộ Stage 2 (5.903 train / 1.005 val, HOG + LinearSVC).",
        ["Biến thể tiền xử lý", "Accuracy (split cũ)", "Macro-F1 (split cũ)", "Thời gian trích HOG", "Thời gian train LinearSVC"],
        ab_rows,
        font_size=9.0,
    )
    add_figure(doc, "reports/preprocessing/figures/ablation_preprocess.png", "Hình C.1: Biểu đồ đối chiếu các biến thể tiền xử lý trong thí nghiệm thăm dò Stage 2 (HOG + LinearSVC).", width_in=5.4)
    add_figure(doc, "reports/classical_cv/pilot/figures/hsv_by_family.png", "Hình C.2: Khảo sát phân bố giá trị kênh màu HSV theo họ biển báo ở giai đoạn thăm dò.", width_in=5.4)

    # ==================== PHỤ LỤC D: ĐƯỜNG CONG HUẤN LUYỆN, MA TRẬN NHẦM LẪN & KIỂM ĐỊNH NHÃN ====================
    doc.add_page_break()
    doc.add_heading("PHỤ LỤC D. ĐƯỜNG CONG HUẤN LUYỆN, MA TRẬN NHẦM LẪN VÀ MẪU KIỂM ĐỊNH NHÃN", level=1)
    add_figure(doc, "reports/stage8_cnn/training_curves.png", "Hình D.1: Đường cong huấn luyện của TrafficSignCNN (64×64) trên clean_v1.", width_in=5.4)
    add_figure(doc, "reports/stage8_cnn/confusion_matrix_cnn.png", "Hình D.2: Ma trận nhầm lẫn của TrafficSignCNN trên 802 mẫu crop validation.", width_in=5.3)
    add_figure(doc, "reports/stage9_resnet18/training_curves_resnet18_fixed.png", "Hình D.3: Đường cong huấn luyện của Transfer Learning ResNet18 (96×96) trên clean_v1 (đã chuẩn hóa tiêu đề).", width_in=5.5)
    add_figure(doc, "reports/stage9_resnet18/confusion_matrix_resnet18.png", "Hình D.4: Ma trận nhầm lẫn của Transfer Learning ResNet18 trên 802 mẫu crop validation.", width_in=5.3)
    add_figure(doc, "reports/classical_cv/pilot/manual_review/fp_review_grid.png", "Hình D.5: Các mẫu vùng nền báo nhầm (False Positives) điển hình của Candidate Generator cổ điển.", width_in=5.4)
    add_figure(doc, "models/yolo/clean_v2_aug/yolo11n/results.png", "Hình D.6: Đường cong huấn luyện YOLO11n v2 trên clean_v2_aug (70 epochs, best.pt tại epoch 55).", width_in=5.4)
    add_figure(doc, "models/yolo/clean_v2_aug/yolo11n/BoxPR_curve.png", "Hình D.7: Đường cong Precision–Recall của trọng số best.pt trên YOLO11n v2 (mAP@0.5 = 0,829 tương ứng 82,94% tại epoch 55).", width_in=5.3)
    add_figure(doc, "models/rtdetr/clean_v2_aug/rtdetr_l/results.png", "Hình D.8: Đường cong huấn luyện RT-DETR-L v2 trên clean_v2_aug (28 epochs, best.pt tại epoch 18).", width_in=5.4)
    add_figure(doc, "reports/comparison/rf_mapped_audit_sample48.png", "Hình D.9: Lưới 48 mẫu bounding boxes rút ngẫu nhiên phân tầng từ nguồn Roboflow sau khi chiếu sang 52 lớp để kiểm định thủ công (45/48 mẫu khớp hoàn toàn).", width_in=5.8)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Saved revised report to {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
