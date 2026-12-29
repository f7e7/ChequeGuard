"""Persian presentation labels for domain values; business rules stay in the engine."""

FIELDS = {
    "document_type": "نوع سند", "amount_numeric": "مبلغ به عدد", "amount_in_words": "مبلغ به حروف",
    "date": "تاریخ", "recipient": "گیرنده", "issuer": "صادرکننده", "bank_name": "بانک",
}
VERDICTS = {"consistent": "سازگار", "inconsistent": "ناسازگار", "uncertain": "نامطمئن؛ نیازمند بازبینی"}
CONFLICTS = {
    "document_type_mismatch": "اختلاف نوع سند", "amount_mismatch": "اختلاف مبلغ عددی",
    "amount_in_words_mismatch": "اختلاف مبلغ حروفی یا اختلاف عدد و حروف", "date_mismatch": "اختلاف تاریخ",
    "recipient_mismatch": "اختلاف گیرنده", "issuer_or_bank_mismatch": "اختلاف صادرکننده یا بانک",
    "semantic_mismatch": "اختلاف معنایی تأییدشده در بازبینی مستقل",
}
COMPARISONS = {"equal": "برابر", "different": "متفاوت", "unresolved": "قابل مقایسه نیست"}
VALIDATIONS = {"valid": "معتبر برای مقایسه", "missing": "موجود نیست", "ambiguous": "مبهم یا ناخوانا",
               "low_confidence": "اطمینان پایین خوانش", "invalid": "قالب نامعتبر"}
RATIONALES = {
    "supported_conflict": "دست‌کم یک اختلاف با شواهد قابل مقایسه تأیید شد. جزئیات اختلاف در جدول آمده است.",
    "insufficient_evidence": "شواهد لازم برای تأیید سازگاری کافی نیست. موارد ناقص را بازبینی کنید.",
    "uncalibrated": "فیلدهای بررسی‌شده برابرند، اما آستانهٔ پذیرش معتبر تنظیم نشده است.",
    "context_review": "فیلدها برابرند، اما شواهد زمینه‌ای برای نتیجهٔ قطعی کافی نیست.",
    "sufficient_evidence": "در فیلدهای بررسی‌شده و در محدودهٔ این روش، ناسازگاری دیده نشد.",
}
STAGES = {"ocr": "خوانش متن (OCR)", "clip": "شباهت تصویر و متن (CLIP)", "blip": "توصیف تصویر (BLIP)"}
STAGE_STATES = {"skipped": "با انتخاب کاربر اجرا نشد",
                "complete": "انجام شد", "unavailable": "در دسترس نیست", "input_rejected": "متن برای مدل قابل پردازش نبود",
                "no_description": "متن مقایسه وارد نشده است", "failed": "خطا در اجرای محلی", "timeout": "مهلت پردازش پایان یافت"}
CONTEXT = {"unavailable": "در دسترس نیست", "uncalibrated": "بدون آستانهٔ معتبر", "concern": "نیازمند بازبینی زمینه",
           "indeterminate": "نامعین", "supports": "همسو با زمینه"}
WARNINGS = {
    "no_validated_acceptance_profile": "پروفایل معتبری برای پذیرش خودکار تنظیم نشده است.",
    "clip_cosine_uncalibrated": "امتیاز CLIP احتمال سازگاری نیست و با آستانهٔ عملیاتی معتبر سنجیده نشده است.",
    "blip_caption_unverified_context_only": "توصیف BLIP تولید مدل است و می‌تواند نادرست باشد؛ متن خوانده‌شدهٔ سند نیست.",
    "blip_caption_may_be_incomplete": "توصیف BLIP به حد طول رسید و ممکن است ناتمام باشد.",
    "blip_cannot_resolve_clip_context": "توصیف BLIP جایگزین بازبینی شواهد زمینه‌ای نیست.",
    "clip_context_concern": "زمینهٔ تصویر و متن نیاز به بازبینی دارد.",
    "clip_context_indeterminate": "شواهد زمینه‌ای نتیجه‌ای روشن ندارند.",
    "ocr_regions_invalid": "داده‌های خوانش متن معتبر نبود.",
}
PROGRESS = {"preprocess": "آماده‌سازی تصویر", "ocr": "بررسی دسترسی خوانش متن", "clip": "محاسبهٔ شباهت CLIP",
            "blip": "تولید توصیف BLIP", "decision": "ترکیب شواهد و مقایسهٔ فیلدها", "save": "ذخیرهٔ نتیجه در تاریخچه"}
PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def digits(value) -> str:
    return str(value).translate(PERSIAN_DIGITS)
