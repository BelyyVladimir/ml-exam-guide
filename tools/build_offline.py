import re
from html import escape
from pathlib import Path

import mistune
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer


ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "A": ("А", "Подготовка данных"),
    "B": ("В", "Анализ и модели"),
    "C": ("С", "Приложение и защита"),
}
TRACKS = {
    "activity": ("Датчики и виды активности", "Данные и ответы идут в одном порядке. Проверка на новых людях."),
    "classification": ("Классификация · Возвраты", "Нужен класс. Один CSV, числа и категории, два или больше классов."),
    "regression": ("Регрессия · Доставка", "Нужно число. Два CSV с общим ключом, проверка на будущих поездках."),
}
BLOCK = re.compile(
    r"^```(?P<language>[^\n]*)\n(?P<code>.*?)^```[ \t]*$"
    r"|(?P<section>^##[ \t]+(?P<number>\d+\.\d+)\.?[ \t]+(?P<title>[^\n]+))"
    r"|(?P<hint>(?:^>[^\n]*(?:\n|$))+)",
    re.M | re.S,
)
markdown = mistune.create_markdown(escape=True, plugins=["table", "strikethrough"])
lexer = PythonLexer(stripnl=False, ensurenl=False)
formatter = HtmlFormatter(nowrap=True)


def icon(name):
    return f'<svg aria-hidden="true"><use href="#{name}"/></svg>'


def cell(content, language="markdown"):
    lang = language.strip().lower()
    if lang in ("md", "markdown"):
        source = content.strip()
        if re.fullmatch(r"### [^\n]+", source):
            return (
                f'<div class="subheading">{markdown(source)}'
                f'<button data-copy data-source="{escape(source)}" title="Скопировать заголовок Markdown" '
                f'aria-label="Скопировать заголовок Markdown">{icon("copy")}</button></div>'
            )
        return (
            f'<div class="cell prose" data-source="{escape(source)}">'
            f'<div class="bar"><span>{icon("text")}Markdown</span>'
            f'<button data-copy>{icon("copy")}Скопировать текст</button></div>'
            f'<div class="body">{markdown(source)}</div></div>'
        )
    source = content.rstrip("\n")
    if lang in ("py", "python", "python3"):
        rendered = highlight(source, lexer, formatter).rstrip("\n")
        label = "Python"
    else:
        rendered = escape(source)
        label = {"powershell": "PowerShell", "bash": "Терминал", "text": "Текст"}.get(lang, escape(language) or "Текст")
    return (
        f'<div class="cell code"><div class="bar"><span>{icon("code")}{label}</span>'
        f'<button class="wrap" aria-pressed="false" title="Перенос строк" aria-label="Перенос строк">{icon("wrap")}</button>'
        f'<button data-copy>{icon("copy")}{"Скопировать текст" if label == "Текст" else "Копировать код"}</button></div>'
        f'<pre tabindex="0"><code>{rendered}</code></pre></div>'
    )


def hint_blocks(text):
    hint = re.sub(r"^> ?", "", text, flags=re.M)
    pattern = r"^```(\w+)\n(.*?)^```[ \t]*$"
    parts = re.split(pattern, hint, flags=re.M | re.S)
    for i in range(0, len(parts), 3):
        if parts[i].strip():
            yield f'<aside>{icon("info")}<div><blockquote>{markdown(parts[i])}</blockquote></div></aside>'
        if i + 2 < len(parts):
            yield '<div class="extra">' + cell(parts[i + 2], parts[i + 1]) + '</div>'


def sections(source, letter):
    first = re.match(r"^#\s+([^\n]+)", source)
    if first:
        source = source[first.end():]
    title = first[1] if first else f"Модуль {letter}"
    number = ""
    blocks = []
    start = 0
    for match in BLOCK.finditer(source):
        prose = source[start:match.start()].strip()
        if prose:
            blocks.append(cell(prose))
        if match["section"]:
            if blocks or number:
                yield number, title, "".join(blocks)
            number, title = match["number"], match["title"].strip()
            blocks = []
        elif match["hint"]:
            blocks.extend(hint_blocks(match["hint"]))
        else:
            blocks.append(cell(match["code"], match["language"]))
        start = match.end()
    if source[start:].strip():
        blocks.append(cell(source[start:]))
    yield number, title, "".join(blocks)


def track_content(root, track):
    menu = []
    routes = []
    pages = []
    keys = set()
    prefix = "" if track == "activity" else track + "-"
    path = "" if track == "activity" else f"variants/{track}/"
    for folder, (letter, topic) in MODULES.items():
        source = (root / path / folder / "guide.md").read_text(encoding="utf-8-sig")
        menu.append(f'<div class="group" data-track="{track}"><h2><b>{letter}</b>{topic}</h2>')
        first = True
        for number, title, blocks in sections(source, letter):
            key = prefix + folder.lower() + number.replace(".", "-")
            if key in keys:
                raise ValueError(f"Повтор номера пункта {number}")
            keys.add(key)
            if first:
                routes.append(
                    f'<div><a href="#{key}"><b>{letter}</b>{topic}{icon("next")}</a>'
                    f'<a href="{path}{folder}/Report_{folder}.ipynb" download>Report_{folder}.ipynb{icon("save")}</a></div>'
                )
                first = False
            short = escape(title if number else "Перед началом")
            label = f"Пункт {number}" if number else f"Модуль {letter}"
            heading = f"## {number}. {title}" if number else f"# {title}"
            menu.append(
                f'<a href="#{key}"><span>{number or icon("start")}</span>'
                f'<div>{short}<small></small></div>{icon("check")}</a>'
            )
            pages.append(
                f'<section id="{key}" data-track="{track}" data-module="Модуль {letter}" data-topic="{topic}" data-number="{number}">'
                f'<div class="eyebrow">{label}<button data-copy data-source="{escape(heading)}" '
                f'title="Скопировать заголовок Markdown" aria-label="Скопировать заголовок Markdown">{icon("copy")}</button></div>'
                f'<h1>{escape(title)}</h1>{blocks}</section>'
            )
        menu.append("</div>")
    return menu, routes, pages


def build(root=ROOT):
    menu, routes, pages, options = [], [], [], []
    for track, (title, intro) in TRACKS.items():
        links, paths, content = track_content(root, track)
        menu.extend(links)
        pages.extend(content)
        routes.append(f'<h2>{title}</h2><p>{intro}</p><div class="routes">{"".join(paths)}</div>')
        options.append(f'<option value="{track}">{title}</option>')
    guide = (root / "variants/README.md").read_text(encoding="utf-8")
    guide = re.sub(r"\[([^\]]+)\]\((classification|regression)/([ABC])/guide.md[^)]*\)",
                   lambda m: f"[{m[1]}](#{m[2]}-{m[3].lower()})", guide)
    _, title, blocks = next(sections(guide, ""))
    pages.append(f'<section id="variants" data-module="Справка" data-topic="{title}"><h1>{title}</h1>{blocks}</section>')
    menu.append(f'<div class="group"><h2>Справка</h2><a href="#variants"><span>{icon("info")}</span>'
                f'<div>Другой датасет<small></small></div></a>')
    help_text = (root / "HELP.md").read_text(encoding="utf-8")
    intro, errors, questions = re.split(r"^## .+\n", help_text, flags=re.M)
    for key, title, source in [
        ("errors", "Если возникла ошибка", intro + errors),
        ("defense", "Вопросы для защиты", questions)
    ]:
        menu.append(f'<a href="#{key}"><span>{icon("info")}</span><div>{title}<small></small></div></a>')
        fragments = re.split(r"^```python\n(.*?)^```", re.sub(r"^# .*\n", "", source), flags=re.M | re.S)
        parts = []
        for i, block in enumerate(fragments):
            if i % 2:
                parts.append(cell(block, "python"))
            else:
                for paragraph in block.strip().split("\n\n"):
                    parts.append(f'<div class="cell prose"><div class="body">{markdown(paragraph)}</div></div>')
        pages.append(
            f'<section id="{key}" data-module="Справка" data-topic="{title}">'
            f'<h1>{title}</h1>{"".join(parts)}</section>'
        )
    menu.append("</div>")
    template = Path(__file__).with_name("offline.html").read_text(encoding="utf-8")
    result = template.replace("{{MENU}}", "\n".join(menu)).replace("{{ROUTES}}", "\n".join(routes))
    result = result.replace("{{TRACKS}}", "".join(options))
    result = result.replace("{{PAGES}}", "\n".join(pages))
    (root / "offline.html").write_text(result, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build()
