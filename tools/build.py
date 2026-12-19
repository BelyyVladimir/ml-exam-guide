import re
from pathlib import Path

import nbformat as nb

from build_offline import build


ROOT = Path(__file__).resolve().parents[1]
APP = r"^```python\n%%writefile app\.py\n.*?^```[ \t]*$"
BLOCK = re.compile(r"^```python\n(.*?)^```[ \t]*$|((?:^>[^\n]*(?:\n|$))+)", re.M | re.S)


def notebook(folder):
    path = ROOT / folder / "guide.md"
    guide = path.read_text(encoding="utf-8-sig")
    if folder == "C":
        app = (path.parent / "app.py").read_text(encoding="utf-8").rstrip()
        block = f"```python\n%%writefile app.py\n{app}\n```"
        guide, count = re.subn(APP, lambda _: block, guide, flags=re.M | re.S)
        assert count == 1
        path.write_text(guide, encoding="utf-8", newline="\n")

    cells = []
    start = 0
    for match in BLOCK.finditer(guide):
        prose = guide[start:match.start()].strip()
        if prose:
            cells.append(nb.v4.new_markdown_cell(prose))
        if match[1]:
            cells.append(nb.v4.new_code_cell(match[1].rstrip()))
        else:
            cells.append(nb.v4.new_markdown_cell(match[2].strip(), metadata={"tags": ["hint"]}))
        start = match.end()
    if guide[start:].strip():
        cells.append(nb.v4.new_markdown_cell(guide[start:].strip()))
    for index, cell in enumerate(cells, start=1):
        cell.id = f"{folder.lower()}-{index:03d}"
    book = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
    })
    nb.validate(book)
    (path.parent / f"Report_{folder}.ipynb").write_text(nb.writes(book) + "\n", encoding="utf-8", newline="\n")
    print(folder, "всего ячеек", len(cells), "код", sum(c.cell_type == "code" for c in cells))


if __name__ == "__main__":
    for module in "ABC":
        notebook(module)
    build()
