"""Chụp A5 từ web thật. Cần Playwright Chromium, pypdfium2, Pillow và EVAL_USER/EVAL_PASS."""

import math
import os
from pathlib import Path
from urllib.parse import quote, urlsplit

from playwright.sync_api import Page, expect, sync_playwright


OUT = Path(__file__).resolve().parent
RESULTS = OUT.parents[2] / "backend/evaluation/results"


def login(page: Page, root: str, user: str, password: str) -> None:
    """Đăng nhập bằng form thật và báo riêng trường hợp sai thông tin."""
    page.goto(root + "/login")
    page.wait_for_function("""Object.keys(document.querySelector('form') || {})
        .some(key => key.startsWith('__reactProps'))""")
    page.locator("input[type=text]").fill(user)
    page.locator("input[type=password]").fill(password)
    with page.expect_response(lambda r: urlsplit(r.url).path.endswith("/auth/login")
                              and r.request.method == "POST") as attempt:
        page.locator("button[type=submit]").click()
    if attempt.value.status in (400, 401, 403):
        raise SystemExit("Đăng nhập thất bại. Kiểm tra EVAL_USER và EVAL_PASS.")
    if not attempt.value.ok:
        raise SystemExit(f"API đăng nhập trả HTTP {attempt.value.status}.")
    page.wait_for_url(root + "/")


def frame(page: Page, name: str, first, last=None) -> None:
    """Chụp nguyên chiều ngang viewport và đủ nội dung từ phần đầu đến phần cuối."""
    last = first if last is None else last
    first.wait_for()
    last.wait_for()
    page.evaluate("document.fonts.ready")
    top = first.evaluate("e => e.getBoundingClientRect().top + scrollY")
    bottom = last.evaluate("e => e.getBoundingClientRect().bottom + scrollY")
    y = max(0, math.floor(top) - 12)
    height = min(page.evaluate("document.documentElement.scrollHeight"), math.ceil(bottom) + 12) - y
    page.screenshot(path=OUT / name, full_page=True, animations="disabled",
                    clip={"x": 0, "y": y, "width": page.viewport_size["width"], "height": height})
    print(name)


def evaluation(page: Page, root: str) -> str:
    """Kiểm nguồn thật, chụp năm ảnh trang đánh giá và trả địa chỉ backend của web."""
    with page.expect_response(lambda r: urlsplit(r.url).path.endswith("/evaluation/summary")
                              and r.request.method == "GET") as response:
        page.goto(root + "/evaluation")
    reply = response.value
    if not reply.ok:
        raise SystemExit(f"API đánh giá trả HTTP {reply.status}; chưa thể chụp minh chứng.")
    summary = reply.json()
    stage = page.get_by_role("region", name="Kết quả end-to-end")
    crop = page.get_by_role("region", name="So sánh cách cắt ROI")
    xai = page.get_by_role("region", name="XAI so với vùng chú thích")
    dup = page.get_by_role("region", name="Kiểm trùng dữ liệu")
    abl = page.get_by_role("region", name="Tiên lượng khi bỏ từng mô thức")
    rec = page.get_by_role("region", name="Đối soát số liệu")
    expect(rec).to_be_visible()
    if "Dữ liệu minh họa" in page.locator("main").inner_text():
        print("CẢNH BÁO: Trang có nhãn Dữ liệu minh họa.")
    for key, filename, section in [
        ("mri_e2e", "mri_e2e_summary.json", stage),
        ("segmentation", "segmentation_eval.json", xai),
        ("duplicates", "duplicates.json", dup),
        ("prognosis_ablation", "prognosis_ablation.json", abl),
        ("reconciliation", "metric_reconciliation.json", rec),
    ]:
        present = (RESULTS / filename).is_file()
        if (present or summary.get(key) is not None) and (
            summary.get(key) is None or "Chưa có số liệu" in section.inner_text()
        ):
            print(f"CẢNH BÁO: Đã có nguồn {filename} nhưng khối {key} còn thiếu số liệu.")
        elif summary.get(key) is None:
            print(f"Chờ nguồn {filename}; ảnh ghi nhận trạng thái hiện tại.")
    title = page.get_by_role("heading", name="Đánh giá lâm sàng", exact=True)
    stages = page.get_by_role("table", name="Lỗi theo chặng")
    frame(page, "01_evaluation_top.png", title, stages if stages.count() else stage)
    page.set_viewport_size({"width": 400, "height": 850})
    # Khi thiếu bảng MRI, đưa bảng thật đầu tiên vào ảnh mobile để kiểm vùng cuộn.
    last = stages if stages.count() else page.locator("main table").first
    if not last.count():
        last = stage
    frame(page, "02_evaluation_mobile.png", title, last)
    if page.evaluate("document.documentElement.scrollWidth > innerWidth"):
        print("CẢNH BÁO: Trang bị tràn ngang ở 400 px.")
    page.set_viewport_size({"width": 1440, "height": 960})
    frame(page, "03_evaluation_crop_xai.png", crop, xai)
    frame(page, "04_evaluation_dup_ablation.png", dup, abl)
    frame(page, "05_evaluation_reconciliation.png", rec)
    return reply.url.rsplit("/evaluation/summary", 1)[0]


def pdf_first_page(content: bytes, destination: Path) -> None:
    """Render trang đầu PDF ở chiều rộng 1440 px để đọc được chữ và bảng."""
    import pypdfium2 as pdfium

    with pdfium.PdfDocument(content) as document:
        page = document[0]
        bitmap = page.render(scale=1440 / page.get_width())
        bitmap.to_pil().convert("RGB").save(destination)


def cases(page: Page, root: str, api: str) -> None:
    """Chụp ba ca demo theo mã ngoài, dùng các endpoint chỉ đọc và PDF đã đủ dữ liệu."""
    headers = {"Authorization": "Bearer " + page.evaluate("localStorage.getItem('token')")}
    for code, status, name, label in [
        ("UCSF-003", "tumor_detected", "06_mri_card_xai_rating.png", "Bác sĩ đánh giá XAI"),
        ("DEMO-KHONG-U", "no_tumor_detected", "07_yellow_card_negative.png", "Không phát hiện u – cần bác sĩ xác nhận"),
        ("DEMO-MRI-LOI", "mri_unreadable", "08_red_card_unreadable.png", "Không đọc được MRI – chưa có kết luận"),
    ]:
        reply = page.request.get(f"{api}/records/analysis/patient/{quote(code)}/full", headers=headers)
        if not reply.ok:
            raise SystemExit(f"Không tải được ca {code}: HTTP {reply.status}.")
        result = reply.json()
        if result.get("mri_status") != status:
            raise SystemExit(f"Ca {code} có trạng thái khác với kịch bản nghiệm thu.")
        image = int(result["image_id"])
        page.goto(f"{root}/results/{int(result['patient_id'])}?imageId={image}")
        if status == "tumor_detected":
            panel = page.get_by_role("region", name=label)
            expect(panel.get_by_role("button")).to_have_count(15)
            frame(page, name, panel)
            # GET report có thể ghi cache nếu phần giải thích phân loại chưa có.
            if result.get("classification_xai_data_url") and not result.get("classification_xai_explanation"):
                print("Bỏ qua PDF: ca demo chưa có giải thích XAI đã lưu.")
                continue
            pdf = page.request.get(f"{api}/records/analysis/image/{image}/report", headers=headers)
            if not pdf.ok or not pdf.body().startswith(b"%PDF-"):
                raise SystemExit(f"Không nhận được PDF của {code}: HTTP {pdf.status}.")
            pdf_first_page(pdf.body(), OUT / "09_pdf_tumor_case.png")
            print("09_pdf_tumor_case.png")
        else:
            banner = page.get_by_text(label, exact=True)
            frame(page, name, page.get_by_role("heading", level=1).first, banner.locator("../.."))


def main() -> None:
    """Đọc cấu hình từ môi trường; sau đăng nhập chỉ cho phép request đọc dữ liệu."""
    user, password = os.getenv("EVAL_USER"), os.getenv("EVAL_PASS")
    if not user or not password:
        raise SystemExit("Thiếu EVAL_USER hoặc EVAL_PASS. Đặt cả hai biến trước khi chạy.")
    root = os.getenv("EVAL_BASE_URL", "http://localhost:3000").rstrip("/")
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 960}, locale="vi-VN",
                                timezone_id="Asia/Ho_Chi_Minh", color_scheme="light", service_workers="block")
        login(page, root, user, password)
        page.route("**/*", lambda r: r.continue_() if r.request.method in {"GET", "HEAD", "OPTIONS"} else r.abort())
        cases(page, root, evaluation(page, root))
        browser.close()


if __name__ == "__main__":
    main()
