"""Static, offline presentation. Never interpolate submitted content into HTML."""

STYLE = """
<style>
:root { color-scheme: light; }
[data-testid="stMain"], [data-testid="stAppViewContainer"], [role="dialog"] {
  direction: rtl; text-align: right;
  --cg-font: Tahoma, 'Noto Sans Arabic', 'DejaVu Sans', sans-serif; font-family: var(--cg-font);
}
[data-testid="stAppViewContainer"] { background: #f3f6f7; }
[data-testid="stMainBlockContainer"] { max-width: 75rem; padding: 2rem clamp(1rem, 3vw, 2.8rem) 3rem; }
[data-testid="stMain"] :is(h1,h2,h3,p,button,input,textarea,[role="option"]) { font-family: var(--cg-font); }
[data-testid="stMain"] :is(h1,h2,h3,p,input,textarea) { text-align: right; }
[data-testid="stMain"] :is(h1,h2,h3) { color: #172f33; }
[data-testid="stMain"] [data-testid="stHeadingWithActionElements"] { justify-content:flex-start; }
[data-testid="stAppHeader"] { background: #f3f6f7; }
.cg-mast { display:flex; align-items:center; justify-content:space-between; gap:0.6rem; padding:.25rem 0 1rem;
  border-bottom:1px solid #d6e0e0; }
.cg-brand { display:flex; align-items:center; gap:.68rem; min-width:0; color:#172f33; }
.cg-mark { display:grid; place-items:center; width:38px; height:38px; flex:none; border-radius:10px;
  background:#155651; color:#fff; font-size:1.15rem; font-weight:700; }
.cg-brand strong { display:block; font-size:1.04rem; letter-spacing:.015em; }
.cg-brand small, .cg-mast > small { color:#435c5d; font-size:.8rem; }
.cg-page { color:#275a55; font-size:.83rem; font-weight:700; letter-spacing:.015em; margin:1.15rem 0 .32rem; }
.cg-hero { position:relative; isolation:isolate; display:grid; grid-template-columns: minmax(0,1.55fr) minmax(0,1fr);
  gap:1.5rem; border-radius:18px; background:#103f3b; color:#f0faf7; padding:clamp(1.3rem, 4vw, 2.75rem); margin:.5rem 0 1rem; }
.cg-hero p { color:#d5e9e3; line-height:1.95; max-width:38ch; margin:.6rem 0 0; }
.cg-hero h1 { color:#fcfffe !important; font-size:clamp(1.5rem,3vw,2.4rem); line-height:1.55; margin:0; }
.cg-hero .cg-eyebrow { color:#a5d7c7; margin:0 0 .5rem; font-size:.84rem; font-weight:700; }
.cg-illustration { align-self:center; justify-self:center; width:100%; max-width:16rem; padding:1.15rem;
  border:1px solid #87bfb1; border-radius:15px; background:#245a53; }
.cg-sheet { border:1px solid #80aea4; border-radius:8px; padding:1.1rem .95rem;
  display:flex; gap:1rem; align-items:center; justify-content:space-between; direction:ltr; }
.cg-paper-lines { display:grid; gap:.58rem; flex:1; }
.cg-paper-lines span { height:3px; border-radius:2px; background:#a5d7c7; }
.cg-paper-lines span:nth-child(2) { width:70%; }
.cg-paper-lines span:nth-child(3) { width:41%; }
.cg-check { display:grid; place-items:center; border-radius:50%; width:2.55rem; height:2.55rem;
  background:#b0dad0; color:#17463f; font-size:1.25rem; font-weight:700; }
.cg-cap { min-height:8.7rem; background:#fff; border:1px solid #dae4e3; border-radius:12px; padding:1.03rem 1.15rem; }
.cg-cap b { color:#174f49; display:block; }
.cg-cap p { margin:.48rem 0 0; color:#435c5d; line-height:1.8; }
[data-testid="stRadioGroup"] { gap:.45rem; flex-wrap:wrap; }
[data-testid="stRadioGroup"] [data-testid="stRadioOption"] { border:1px solid #d6e0e0; border-radius:9px;
  padding:.38rem .66rem; background:#fff; margin:0; }
[data-testid="stRadioGroup"] [data-testid="stRadioOption"][data-selected="true"] { border-color:#176e64; background:#e4f2ee; }
[data-testid="stFileUploaderDropzoneInstructions"] span { font-size:0; }
[data-testid="stFileUploaderDropzoneInstructions"] span::after {
  content:'تا ۱۰ مگابایت · PNG / JPEG / TIFF'; font-size:.77rem; }
[data-testid="stFileUploaderDropzone"] > span > [data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"] {
  position:absolute; width:1px; height:1px; overflow:hidden; clip-path:inset(50%); }
[data-testid="stFileUploaderDropzone"] > span > [data-testid="stBaseButton-secondary"]::after {
  content:'انتخاب فایل'; font-size:.89rem; white-space:nowrap; }
[data-testid="stMain"] [data-testid="stImageCaption"] { text-align:center; }
.cg-table { overflow-x:auto; background:#fff; border:1px solid #d6e0e0; border-radius:11px; }
.cg-table table { width:100%; min-width:35rem; border-collapse:collapse; text-align:right; color:#172f33; }
.cg-table th, .cg-table td { border-bottom:1px solid #e1e9e9; padding:.7rem .75rem; overflow-wrap:anywhere; }
.cg-table th { background:#e5efee; color:#174f49; font-weight:700; }
.cg-table tr:last-child td { border-bottom:0; }
.cg-table tbody tr:nth-child(even) { background:#f7faf9; }
[data-testid="stMain"] [data-testid="stText"] { unicode-bidi:plaintext; white-space:pre-wrap; overflow-wrap:anywhere; }
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding-top:1.4rem; }
  .cg-hero { grid-template-columns:1fr; gap:.5rem; }
  .cg-illustration { display:none; }
  .cg-cap { min-height:0; }
  .cg-mast > small { text-align:left; }
}
</style>
"""

MASTHEAD = """
<div class="cg-mast" lang="fa" dir="rtl">
  <div class="cg-brand"><span class="cg-mark" aria-hidden="true">✓</span>
  <div><strong dir="ltr">ChequeGuard</strong><small>پایش ناسازگاری سند</small></div></div>
  <small>نسخهٔ پژوهشی · پردازش محلی</small>
</div>
"""

HERO = """
<section class="cg-hero" lang="fa" dir="rtl">
  <div><p class="cg-eyebrow">تحلیل تصویر و متن سند مالی</p>
  <h1>سند و اطلاعات ثبت‌شده را کنار هم بررسی کنید</h1>
  <p>تصویر سند و متن مستقل ثبت‌شده را وارد کنید. چک‌گارد شواهد، اختلاف‌های قابل تأیید و موارد نیازمند بازبینی را جداگانه نمایش می‌دهد.</p></div>
  <div class="cg-illustration" aria-hidden="true"><div class="cg-sheet">
  <div class="cg-paper-lines"><span></span><span></span><span></span></div><div class="cg-check">✓</div>
  </div></div>
</section>
"""
