import sys
from pathlib import Path

import nbformat as nb


ROOT = Path(__file__).resolve().parents[1]


def prepare(number):
    if not number.isascii() or not number.isdigit() or int(number) < 1:
        raise SystemExit("Вместо номера места укажи положительное целое число.")
    for letter in "ABC":
        folder = ROOT / letter
        target = folder / f"Report_{number}.ipynb"
        if target.exists():
            print("Уже существует, оставлен без изменений", target)
            continue
        book = nb.read(folder / f"Report_{letter}.ipynb", as_version=4)
        kept = []
        for cell in book.cells:
            if "hint" in cell.metadata.get("tags", []):
                continue
            if cell.cell_type == "markdown":
                if "```powershell" in cell.source:
                    continue
                cell.source = cell.source.replace("Report_[N].ipynb", target.name)
            kept.append(cell)
        book.cells = kept
        nb.validate(book)
        with target.open("x", encoding="utf-8") as file:
            nb.write(book, file)
        print("Создан черновик", target)
    print("Сверь выводы с новым запуском, заполни скобки и сохрани каждую тетрадку с результатами.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Пример для рабочего места 12: python tools/reports.py 12")
    prepare(sys.argv[1])
