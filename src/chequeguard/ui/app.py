"""Small skeleton UI. No upload, OCR, embedding, captioning or classification."""

from __future__ import annotations

import logging

import streamlit as st

from chequeguard.core.errors import ChequeGuardError
from chequeguard.core.startup import Application, initialize_application


@st.cache_resource
def get_application() -> Application:
    # Application holds settings/path metadata, not a shared sqlite connection.
    return initialize_application()


def main() -> None:
    st.set_page_config(page_title="ChequeGuard", layout="centered")
    # Static styling only: no user text is interpolated into HTML.
    st.markdown(
        '<style>[data-testid="stMain"] {direction: rtl; text-align: right;}</style>',
        unsafe_allow_html=True,
    )
    st.title("ChequeGuard")
    st.caption("زیرساخت اولیه پروژه؛ تحلیل اسناد هنوز پیاده‌سازی نشده است.")
    try:
        application = get_application()
        status = application.status()
    except ChequeGuardError:
        logging.getLogger("chequeguard").exception("UI infrastructure initialization failed")
        st.error("راه‌اندازی زیرساخت ناموفق بود. گزارش برنامه را بررسی کنید.")
        st.stop()
    except Exception:
        logging.getLogger("chequeguard").exception("Unexpected UI infrastructure failure")
        st.error("خطای داخلی رخ داد. گزارش برنامه را بررسی کنید.")
        st.stop()
    if status.ready:
        st.success("زیرساخت برنامه و پایگاه داده آماده است.")
    else:
        st.error("زیرساخت برنامه آماده نیست. گزارش برنامه را بررسی کنید.")
    st.write("اجرا: محلی، فقط با پردازنده و بدون بارگذاری مدل")
    st.warning("OCR فارسی در محیط فعلی در دسترس نیست. CLIP و BLIP هنوز پیاده‌سازی نشده‌اند.")
    st.info("در این مرحله هیچ تصویر یا متن مالی پردازش یا طبقه‌بندی نمی‌شود.")


if __name__ == "__main__":
    main()
