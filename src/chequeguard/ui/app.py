"""Streamlit entry point for the Persian, local ChequeGuard interface."""

import logging

import streamlit as st

from chequeguard.core.errors import ChequeGuardError
from chequeguard.core.startup import Application, initialize_application
from chequeguard.storage.analyses import AnalysisHistory
from chequeguard.ui.styles import MASTHEAD, STYLE
from chequeguard.ui.views import about, analysis_page, history_page, home, latest_page

_LOG = logging.getLogger("chequeguard")
NAVIGATION = ("خانه", "تحلیل سند", "نتایج", "تاریخچه", "دربارهٔ پروژه")


@st.cache_resource
def get_application() -> Application:
    # Model children and SQLite connections exist only for their own operation.
    return initialize_application()


def main() -> None:
    st.set_page_config(page_title="چک‌گارد | ChequeGuard", layout="wide")
    st.html(STYLE)
    st.html(MASTHEAD)
    try:
        application = get_application()
    except ChequeGuardError:
        _LOG.exception("UI infrastructure initialization failed")
        st.error("راه‌اندازی برنامه ناموفق بود. دسترسی به پوشه‌ها و پایگاه داده را بررسی کنید.")
        return
    except Exception:
        _LOG.exception("Unexpected UI infrastructure failure")
        st.error("خطای داخلی در راه‌اندازی رخ داد. گزارش برنامه را بررسی کنید.")
        return

    page = st.radio("بخش‌های برنامه", NAVIGATION, horizontal=True, label_visibility="collapsed", key="navigation")
    history = AnalysisHistory(application.database)
    if page != NAVIGATION[1]:
        st.session_state.pop("preview", None)
    try:
        if page == NAVIGATION[0]:
            home()
        elif page == NAVIGATION[1]:
            analysis_page(application)
        elif page == NAVIGATION[2]:
            latest_page(history)
        elif page == NAVIGATION[3]:
            history_page(history)
        else:
            about()
    except ChequeGuardError:
        _LOG.error("UI storage or analysis operation failed")
        st.error("خواندن یا ذخیرهٔ نتیجه ممکن نیست. وضعیت پایگاه داده و گزارش برنامه را بررسی کنید.")


if __name__ == "__main__":
    main()
