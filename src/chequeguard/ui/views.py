"""Persian Streamlit views, driven by application services and saved snapshots."""

from datetime import datetime
from hashlib import sha256
from html import escape
import logging

import streamlit as st

from chequeguard.core.analysis import AnalysisBusy, analyze_document, preview_document
from chequeguard.core.errors import StorageError
from chequeguard.decision import Submission
from chequeguard.extraction import FieldName
from chequeguard.preprocessing import ImageValidationError
from chequeguard.storage.analyses import AnalysisHistory, SavedAnalysis
from chequeguard.ui.labels import (COMPARISONS, CONFLICTS, CONTEXT, FIELDS, PROGRESS, RATIONALES, STAGES,
                                   STAGE_STATES, VALIDATIONS, VERDICTS, WARNINGS, digits)
from chequeguard.ui.styles import HERO

_LOG = logging.getLogger("chequeguard")
_HISTORY_PAGE = 20
_QUALITY_FLAGS = {"low_contrast": "کنتراست پایین", "low_edge_detail": "جزئیات کم", "low_resolution": "وضوح پایین",
                  "nearly_uniform": "تصویر تقریباً یکنواخت",
                  "skew_unresolved": "اصلاح زاویه قطعی نبود", "skew_outside_limit": "زاویهٔ سند زیاد است"}


def home() -> None:
    st.html(HERO)
    for column, (heading, detail) in zip(st.columns(3), (
        ("آماده‌سازی تصویر", "نسخهٔ اصلی و نسخهٔ آماده‌شده را پیش از تحلیل کنار هم ببینید."),
        ("شواهد قابل بررسی", "اختلاف فیلدها، شباهت تصویر و متن و توصیف تصویر جداگانه گزارش می‌شوند."),
        ("تاریخچهٔ محلی", "نتایج تحلیل در پایگاه دادهٔ همین دستگاه نگهداری می‌شوند."),
    ), strict=True):
        column.html(f'<div class="cg-cap" lang="fa"><b>{heading}</b><p>{detail}</p></div>')
    st.subheader("شروع بررسی")
    st.write("از بخش «تحلیل سند» یک تصویر واضح بارگذاری کنید، اطلاعات ثبت‌شده را از منبعی مستقل وارد کنید و «شروع تحلیل» را بزنید.")
    st.warning("در این محیط OCR فارسی در دسترس نیست و پروفایل پذیرش معتبر نداریم. نتیجهٔ نامطمئن نیاز به بازبینی دارد؛ این سامانه اصالت سند را تأیید نمی‌کند.")


def _submitted_fields() -> Submission:
    left, right = st.columns(2)
    options = {"": "وارد نشده", "چک": "چک", "رسید": "رسید", "حواله": "حواله"}
    values = {
        FieldName.DOCUMENT_TYPE: left.selectbox("نوع سند ثبت‌شده", list(options), format_func=options.__getitem__),
        FieldName.DATE: right.text_input("تاریخ ثبت‌شده (هجری شمسی)", placeholder="۱۴۰۴/۰۲/۱۵", max_chars=32),
    }
    pairs = ((FieldName.AMOUNT_NUMERIC, FieldName.AMOUNT_IN_WORDS), (FieldName.RECIPIENT, FieldName.ISSUER))
    for first, second in pairs:
        values[first] = left.text_input(FIELDS[first], max_chars=180)
        values[second] = right.text_input(FIELDS[second], max_chars=180)
    values[FieldName.BANK_NAME] = left.text_input(FIELDS[FieldName.BANK_NAME], max_chars=180)
    currencies = {None: "در خود مبلغ نوشته شده / مشخص نیست", "rial": "ریال", "toman": "تومان"}
    currency = right.selectbox("واحد اعلام‌شدهٔ هر دو مبلغ", list(currencies), format_func=currencies.__getitem__)
    description = st.text_area("توضیح مستقل فارسی برای مقایسهٔ تصویر و متن", max_chars=400,
                               placeholder="نمونه: چک تمرینی برای پرداخت هزینهٔ خرید تجهیزات")
    return Submission({key: value.strip() for key, value in values.items() if value.strip()},
                      description.strip(), currency=currency, date_is_solar_hijri=True)


def _prepare_upload(upload):
    data = upload.getvalue()
    digest = sha256(data).hexdigest()
    cached = st.session_state.get("preview")
    if cached is None or cached.image_sha256 != digest:
        st.session_state.pop("preview", None)
        cached = preview_document(data)
        st.session_state["preview"] = cached
    return data, cached


def analysis_page(application) -> None:
    st.header("تحلیل سند")
    st.caption("یک تصویر بارگذاری کنید و هر مقدار نامشخص را خالی بگذارید.")
    upload = st.file_uploader("تصویر سند", type=("png", "jpg", "jpeg", "tif", "tiff"), key="document_upload",
                              help="یک فایل PNG، JPEG یا TIFF تک‌صفحه‌ای، حداکثر ۱۰ مگابایت.")
    if upload is None:
        st.session_state.pop("preview", None)
        st.info("پس از بارگذاری، تصویر اصلی و نسخهٔ آماده‌شده در این بخش نمایش داده می‌شوند.")
        return
    try:
        data, previews = _prepare_upload(upload)
    except (ImageValidationError, ValueError):
        st.error("فایل قابل خواندن نیست یا از محدودیت نوع، اندازه یا ابعاد تصویر خارج است.")
        return
    st.subheader("پیش‌نمایش")
    original, processed = st.columns(2)
    original.image(previews.original_jpeg, caption="تصویر بارگذاری‌شده", width="stretch")
    processed.image(previews.processed_jpeg, caption="نسخهٔ آماده‌شده برای خوانش", width="stretch")
    flags = [_QUALITY_FLAGS[key] for key in dict.fromkeys(previews.quality_flags) if key in _QUALITY_FLAGS]
    if flags:
        st.warning("کیفیت تصویر: " + "، ".join(flags))
    st.info("خوانش خودکار فارسی در دسترس نیست. فقط اختلاف عدد و حروف در ثبت شما قابل تأیید است. برای مقایسه با CLIP توضیح کوتاهی وارد کنید.")
    with st.form(f"registered_document_{previews.image_sha256}"):
        st.subheader("اطلاعات ثبت‌شده")
        st.caption("مبالغ را با واحد وارد کنید یا واحد هر دو را مشخص کنید. تاریخ را به ترتیب سال، ماه، روز بنویسید.")
        submission = _submitted_fields()
        include_caption = st.checkbox("تولید توصیف کمکی با BLIP", value=True,
                                      help="برای کاهش زمان پردازش می‌توانید این گزینه را خاموش کنید. توصیف مدل فیلدهای سند را تأیید نمی‌کند.")
        st.caption("نتیجه و اطلاعات فیلدها در تاریخچهٔ محلی ذخیره می‌شوند. از سند واقعی یا محرمانه استفاده نکنید.")
        submit = st.form_submit_button("شروع تحلیل", type="primary")
    if not submit:
        return
    progress = st.status("تحلیل محلی در حال اجراست…", expanded=True)
    try:
        result = analyze_document(application, data, submission, lambda step: progress.write(PROGRESS[step]),
                                  include_caption=include_caption)
    except AnalysisBusy:
        progress.update(label="پردازنده مشغول است", state="error")
        st.warning("تحلیل دیگری در حال اجراست. پس از پایان آن دوباره تلاش کنید.")
    except StorageError:
        progress.update(label="ذخیرهٔ نتیجه ناموفق بود", state="error")
        st.error("دسترسی به پایگاه داده ممکن نیست. وضعیت فضای ذخیره‌سازی را بررسی کنید.")
    except ImageValidationError:
        progress.update(label="تصویر قابل پردازش نیست", state="error")
        st.error("یک تصویر سالم و خوانا بارگذاری کنید.")
    except Exception:
        _LOG.error("Unexpected analysis failure")  # Keep submitted text, filenames and image details out of logs.
        progress.update(label="تحلیل کامل نشد", state="error")
        st.error("خطای داخلی در تحلیل رخ داد. دوباره تلاش کنید یا گزارش برنامه را بررسی کنید.")
    else:
        progress.update(label="تحلیل پایان یافت و ذخیره شد", state="complete", expanded=False)
        st.session_state["latest_analysis"] = result.summary.id
        result_view(result)


def _value(value) -> str:
    if isinstance(value, dict):
        if "unit" in value:
            unit = "تومان" if value["unit"] == "toman" else "ریال"
            return f"{digits(format(value['value'], ','))} {unit}"
        return digits(f"{value['year']:04d}/{value['month']:02d}/{value['day']:02d}")
    return {"cheque": "چک", "voucher": "حواله", "receipt": "رسید"}.get(value, value or "—")


def _missing_label(item: str) -> str:
    if item in STAGES:
        return STAGES[item]
    side, _, field = item.partition(".")
    if field == "description":
        return "توضیح مستقل ثبت‌شده"
    return ("شاهد تصویری: " if side == "image" else "مقدار ثبت‌شده: ") + FIELDS.get(field, "شاهد ضروری")


def _table(rows: list[dict[str, str]]) -> None:
    columns = list(reversed(rows[0]))
    headers = "".join(f'<th scope="col">{escape(key)}</th>' for key in columns)
    cells = "".join("<tr>" + "".join(f"<td>{escape(row[key])}</td>" for key in columns) + "</tr>" for row in rows)
    st.html('<div class="cg-table" lang="fa" dir="rtl" role="region" tabindex="0" '
            'aria-label="جدول مقایسهٔ فیلدها"><table>'
            f'<thead><tr>{headers}</tr></thead><tbody>{cells}</tbody></table></div>')


def _missing_model(evidence, stage: str) -> str:
    status = evidence["stages"][stage]
    return "خروجی مدل برای این ورودی پذیرفته نشد." if status == "complete" else STAGE_STATES[status]


def result_view(saved: SavedAnalysis) -> None:
    st.subheader("نتیجهٔ تحلیل")
    evidence = saved.evidence
    decision = evidence["decision"]
    classification = saved.summary.classification
    {"consistent": st.success, "inconsistent": st.error, "uncertain": st.warning}[classification](VERDICTS[classification])
    if any(check["source"] == "submission" and check["status"] == "different"
           for check in decision["amount_cross_checks"]):
        st.write("مبلغ عددی و حروفی در اطلاعات ثبت‌شده با هم متفاوت‌اند. این اختلاف در خود ثبت است و از تصویر استخراج نشده است.")
    else:
        st.write(RATIONALES[decision["rationale"]])
    if decision["review_required"]:
        st.caption("بازبینی انسانی لازم است. این نتیجه دربارهٔ اصالت یا اعتبار بانکی سند نیست.")
    confirmed = [CONFLICTS[code] for code in decision["conflict_categories"] if code in CONFLICTS]
    st.markdown("**اختلاف‌های تأییدشده**")
    st.write("، ".join(confirmed) if confirmed else "اختلاف تأییدشده‌ای ثبت نشده است.")
    missing = decision["missing_evidence"]
    if missing:
        with st.expander(f"شواهد ناقص یا ناخوانا ({digits(len(missing))} مورد)"):
            st.text("\n".join(_missing_label(code) for code in missing))
    invalid = [FIELDS[row["field"]] for row in decision["field_results"]
               if row["submitted"]["status"] in {"invalid", "ambiguous"}]
    if invalid:
        st.warning("مقادیر مبهم یا نامعتبر ثبت‌شده را بازبینی کنید: " + "، ".join(invalid))
    st.subheader("فیلدهای ساختاریافته و مقایسه")
    _table([{"مقایسه": COMPARISONS[row["status"]],
             "وضعیت خوانش": VALIDATIONS[(row["image"] or {}).get("status", "missing")],
             "از تصویر": _value((row["image"] or {}).get("normalized_value")),
             "ثبت‌شده": _value(row["submitted"]["normalized_value"]), "فیلد": FIELDS[row["field"]]}
            for row in decision["field_results"]])
    with st.expander("جزئیات فیلدها و مقایسهٔ عدد با حروف"):
        for row in decision["field_results"]:
            st.markdown("**" + FIELDS[row["field"]] + "**")
            submitted = row["submitted"]
            st.text((submitted["original"] or "—") + " · " + VALIDATIONS[submitted["status"]])
            region_scores = [source["confidence"] for candidate in (row["image"] or {}).get("candidates", ())
                             for source in candidate["sources"]]
            if region_scores:
                st.caption("کمترین امتیاز خام خوانش: " + digits(f"{min(region_scores):.3f}"))
        for check in decision["amount_cross_checks"]:
            source = "تصویر" if check["source"] == "image" else "ثبت‌شده"
            st.write(f"عدد و حروف ({source}): {COMPARISONS[check['status']]}")
    st.subheader("شواهد مدل‌ها")
    similarity, caption = st.columns(2)
    with similarity:
        st.markdown("**شباهت تصویر و متن (CLIP)**")
        score = decision["clip_cosine"]
        if score is not None:
            st.text(digits(f"{score:.4f}"))
            st.caption(WARNINGS["clip_cosine_uncalibrated"] if decision["clip_context"] == "uncalibrated"
                       else CONTEXT[decision["clip_context"]])
        else:
            st.caption(_missing_model(evidence, "clip"))
    with caption:
        st.markdown("**توصیف تولیدشده (BLIP)**")
        if decision["blip_caption"]:
            st.text(decision["blip_caption"])
            st.caption(WARNINGS["blip_caption_unverified_context_only"])
        else:
            st.caption(_missing_model(evidence, "blip"))
    with st.expander("متن خوانده‌شده از تصویر (OCR)"):
        if evidence["ocr_regions"]:
            for region in evidence["ocr_regions"]:
                st.text(region["text"])
        else:
            st.info("متنی از تصویر استخراج نشده است؛ خوانش فارسی در این اجرا در دسترس نیست.")
    with st.expander("وضعیت اجرا و هشدارها"):
        for stage, status in evidence["stages"].items():
            st.write(STAGES[stage] + ": " + STAGE_STATES[status])
        for code in decision["warnings"]:
            st.write(WARNINGS.get(code, "یکی از شواهد به دلیل ناسازگاری با ورودی یا تنظیمات پذیرفته نشد."))
        st.caption("زمان پردازش تا آماده شدن نتیجه: " + digits(f"{evidence['elapsed_ms'] / 1000:.1f}") + " ثانیه")


def latest_page(history: AnalysisHistory) -> None:
    analysis_id = st.session_state.get("latest_analysis")
    saved = history.get(analysis_id) if analysis_id else None
    if saved is not None:
        result_view(saved)
    else:
        st.header("نتایج")
        st.info("هنوز در این نشست تحلیلی ثبت نشده است. برای دیدن نتایج قبلی به «تاریخچه» بروید.")


def _time(value: str) -> str:
    return digits(datetime.fromisoformat(value).strftime("%Y/%m/%d · %H:%M")) + " (UTC)"


def history_page(history: AnalysisHistory) -> None:
    st.header("تاریخچهٔ تحلیل‌ها")
    st.caption("نتایج در پایگاه دادهٔ محلی نگهداری می‌شوند؛ تصویر بارگذاری‌شده در تاریخچه ذخیره نمی‌شود.")
    page = st.session_state.setdefault("history_page", 0)
    batch = history.list(offset=page*_HISTORY_PAGE, limit=_HISTORY_PAGE+1)
    if not batch:
        st.info("هنوز تحلیلی در این صفحه ثبت نشده است.")
    else:
        labels = {row.id: VERDICTS[row.classification] + " — " + _time(row.created_at) + " · " + row.id[:8]
                  for row in batch[:_HISTORY_PAGE]}
        selected = st.selectbox("انتخاب نتیجه برای مشاهده", list(labels), format_func=labels.__getitem__)
        saved = history.get(selected)
        if saved is not None:
            result_view(saved)
    older, newer = st.columns(2)
    if older.button("قدیمی‌تر", disabled=len(batch) <= _HISTORY_PAGE):
        st.session_state["history_page"] += 1
        st.rerun()
    if newer.button("جدیدتر", disabled=page == 0):
        st.session_state["history_page"] -= 1
        st.rerun()


def about() -> None:
    st.header("دربارهٔ چک‌گارد")
    st.write("نمونهٔ دانشگاهی برای طراحی و مقایسهٔ روش‌های تشخیص ناسازگاری معنایی میان متن و تصویر چک یا سند معتبر.")
    st.subheader("معماری و مدل‌ها")
    st.write("پردازش تصویر، خوانش متن، استخراج فیلدها و تحلیل چندوجهی از رابط کاربری جدا هستند. اجرا محلی، روی CPU و همراه با تاریخچهٔ SQLite است.")
    st.write("برای شباهت از CLIP چندزبانه و برای توصیف کمکی از BLIP Base استفاده می‌شود. موتور مقایسه از قواعد قطعی مبلغ، تاریخ و فیلدهای هویتی استفاده می‌کند. مسیر PaddleOCR در این محیط تأیید نشده است.")
    st.subheader("روش ارزیابی و محدودیت‌ها")
    st.write("پژوهش با داده‌های مصنوعی و جداسازی خانواده‌های اسناد انجام شد. به دلیل در دسترس نبودن OCR، مقایسهٔ وابسته به خوانش از رونویسی مرجع استفاده کرد. این داده‌ها نمایندهٔ اسناد بانکی واقعی نیستند.")
    st.warning("شباهت و توصیف مدل جایگزین خواندن مقادیر نیستند. خروجی سامانه برای تصمیم بانکی، تأیید اصالت یا تشخیص جعل مناسب نیست.")
