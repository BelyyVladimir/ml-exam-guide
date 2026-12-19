import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare(number, variant=None):
    if not number.isascii() or not number.isdigit() or int(number) < 1:
        raise SystemExit("Вместо номера места укажи положительное целое число.")
    if variant not in (None, "classification", "regression"):
        raise SystemExit("Укажи classification или regression. Для датчиков оставь только номер места.")
    root = ROOT / "variants" / variant if variant else ROOT
    for letter in "ABC":
        folder = root / letter
        target = folder / f"Report_{number}.ipynb"
        if target.exists():
            print("Уже существует, оставлен без изменений", target)
            continue
        template = (folder / f"Report_{letter}.ipynb").read_bytes()
        with target.open("xb") as file:
            file.write(template)
        print("Создан черновик", target)
    print("Выполни ячейки, сверь числа в тексте с результатами и сохрани отчёты.")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("Пример для классификации — python tools/reports.py 12 classification")
    prepare(*sys.argv[1:])
