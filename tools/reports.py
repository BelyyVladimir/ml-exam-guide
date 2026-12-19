import sys
from pathlib import Path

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
        template = (folder / f"Report_{letter}.ipynb").read_bytes()
        with target.open("xb") as file:
            file.write(template)
        print("Создан черновик", target)
    print("Выполни ячейки, сверь числа в тексте с результатами и сохрани отчёты.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Пример для рабочего места 12: python tools/reports.py 12")
    prepare(sys.argv[1])
