"""Build the ICARS 2027 poster PDF from poster.html with headless Google Chrome.

    venv/bin/python article/poster_build/make_figures.py   # regenerate figures
    venv/bin/python article/poster_build/build_poster.py   # print article/ICARS2027_poster.pdf
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HTML = HERE / "poster.html"
PDF = HERE.parent / "ICARS2027_poster.pdf"

CHECK_JS = """
<script>
window.addEventListener('load', () => {
  const m = document.querySelector('main');
  const out = {main_overflow_px: m.scrollHeight - m.clientHeight,
               poster_overflow_px: document.querySelector('.poster').scrollHeight - document.querySelector('.poster').clientHeight};
  document.querySelectorAll('.card, .kpi, .msg').forEach((el, i) => {
    if (el.scrollHeight > el.clientHeight + 1 || el.scrollWidth > el.clientWidth + 1) out['card_' + i] = el.querySelector('h2') ? el.querySelector('h2').innerText : el.className;
  });
  const pre = document.createElement('pre'); pre.id = 'layout-check'; pre.textContent = JSON.stringify(out);
  document.body.appendChild(pre);
});
</script>
"""


def chrome() -> str:
    for name in ("google-chrome", "chromium", "chromium-browser"):
        path = shutil.which(name)
        if path:
            return path
    sys.exit("Google Chrome/Chromium not found")


def layout_check(exe: str) -> str:
    tmp = HERE / "_layout_check.html"
    tmp.write_text(HTML.read_text(encoding="utf-8").replace("</body>", CHECK_JS + "</body>"), encoding="utf-8")
    try:
        dom = subprocess.run(
            [exe, "--headless=new", "--disable-gpu", "--window-size=3179,4494", "--virtual-time-budget=5000",
             "--dump-dom", tmp.as_uri()],
            capture_output=True, text=True, check=True,
        ).stdout
    finally:
        tmp.unlink(missing_ok=True)
    m = re.search(r'<pre id="layout-check">(.*?)</pre>', dom, re.S)
    return m.group(1) if m else "layout check unavailable"


def main() -> None:
    exe = chrome()
    print("layout:", layout_check(exe))
    subprocess.run(
        [exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=5000",
         f"--print-to-pdf={PDF}", HTML.as_uri()],
        check=True, capture_output=True,
    )
    print(f"wrote {PDF} ({PDF.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
