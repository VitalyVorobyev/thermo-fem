#!/usr/bin/env python3
"""Check the built book for math or citations that were left unrendered."""
import html.parser
import pathlib
import re
import sys

OUT = pathlib.Path(__file__).resolve().parent.parent / "book/book"


class Text(html.parser.HTMLParser):
    """Collects visible text of <main>, without code and rendered math."""

    def __init__(self):
        super().__init__()
        self.stack, self.text = [], []

    def handle_starttag(self, tag, attrs):
        if tag not in ("br", "img", "hr", "meta", "link", "input", "path", "col"):
            self.stack.append((tag, dict(attrs).get("class") or ""))

    def handle_endtag(self, tag):
        while self.stack and self.stack.pop()[0] != tag:
            pass

    def handle_data(self, data):
        inside = {t for t, _ in self.stack}
        if "main" in inside and not inside & {"code", "script", "style"} and not any("katex" in c for _, c in self.stack):
            self.text.append(data)


errors = []
for page in sorted(OUT.glob("*.html")):
    if page.name in ("print.html", "404.html", "toc.html"):
        continue
    source = page.read_text()
    parser = Text()
    parser.feed(source)
    text = "".join(parser.text)
    errors += [f"{page.name}: unrendered {m!r}" for m in re.findall(r"\$[^$\n]{0,40}|\\[()\[\]]|\{\{[^}]*\}\}|\\[a-z]{3,}|<a\s[^>]{0,40}", text)]
    errors += [f"{page.name}: KaTeX error"] * source.count("katex-error")
print("\n".join(errors) if errors else "book pages rendered")
sys.exit(bool(errors))
