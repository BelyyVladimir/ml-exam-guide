# Модуль В. От зависимостей между признаками до готовой модели

> **Старт.** Открой `B/Report_B.ipynb` и сохрани копию рядом как `Report_12.ipynb` со своим номером. Работай из папки `B`. Запускай каждую ячейку один раз по порядку. Значения из примеров замени по своему выводу. Подсказки в цитатах удали перед сдачей.

> **Маршрут.** Выбери один источник данных → исследуй зависимости только на train → настрой три модели → один раз сравни на test → сохрани лучшую вместе с обработкой → проверь архив. Если время ограничено, сразу запускай подбор из 2.4 после подготовки данных и проверки групп. Пока он идёт, заполни обоснования в Markdown. Перед сдачей верни ячейки в порядок задания.

## 2.1. Данные и выбор пяти методов

### Шаг 1. Выбери источник

> **Что менять.** Если выполнил А, оставь `SOURCE = "A"`. Если получил только `data.zip` из А, распакуй из него `train.csv` и `test.csv` в `A/result`. Если собственных таблиц нет, укажи `SOURCE = "prep"`. Понадобятся `input/data_prep.csv` и `input/labels.csv`. Выбирай ровно один путь. Исправь `INPUT` или `A_DIR`, если перенёс файлы.

```python
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.metrics import ConfusionMatrixDisplay, f1_score, roc_curve, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

SOURCE = "A"
A_DIR = Path("../A/result")
INPUT = Path("../input")
SEED = 42
ID = "subj_id"
TARGET = "activity"
CLASSES = {"walking", "descending stairs", "driving", "non-study activity"}
FEATURES = [f"{place}_{axis}" for place in ["lw", "lh", "la", "ra"] for axis in "xyz"]

print("Открыта папка", Path.cwd())
print("Нужные поля", FEATURES)
```

> **Почему у А две версии.** В `train_prepared.csv` медианы уже посчитаны на всём train. При проверке по частям эти медианы учитывали бы валидационные строки. Поэтому дальше берём `train.csv` и заново обучаем обработку внутри каждого разбиения. Если исходного А нет, в отчёте укажи, что использован выданный `data_prep.csv` и способ его предварительного заполнения неизвестен.

```python
if SOURCE == "A":
    train = pd.read_csv(A_DIR / "train.csv", dtype={ID: "string"})
    test = pd.read_csv(A_DIR / "test.csv", dtype={ID: "string"})
elif SOURCE == "prep":
    data = pd.read_csv(INPUT / "data_prep.csv", sep=",", dtype={ID: "string"}, skip_blank_lines=False)
    label_path = INPUT / "labels.csv"
    if not label_path.is_file():
        label_path = INPUT / "labels (1).csv"
    labels = pd.read_csv(label_path, skip_blank_lines=False)
    assert len(data) == len(labels) and list(labels.columns) == [TARGET]
    assert TARGET not in data and data[ID].notna().all()
    data[TARGET] = labels[TARGET].astype("string").str.strip().str.lower()
    data = data.loc[data[TARGET] != "ascending stairs"].drop_duplicates().reset_index(drop=True)
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    a, b = next(split.split(data, groups=data[ID]))
    train, test = data.iloc[a].reset_index(drop=True), data.iloc[b].reset_index(drop=True)
else:
    raise ValueError('Укажи "A" или "prep"')

for name, part in [("train", train), ("test", test)]:
    missing = set(FEATURES + [ID, TARGET]) - set(part.columns)
    assert not missing, f"{name}, проверь поля: {missing}"
    assert part[[ID, TARGET]].notna().all().all()
    assert set(part[TARGET]) == CLASSES, part[TARGET].value_counts()
    print(name, part.shape, "участников", part[ID].nunique())
assert set(train[ID]).isdisjoint(test[ID]), "Общие участники, повтори разделение"
display(pd.DataFrame({"train": train[TARGET].value_counts(), "test": test[TARGET].value_counts()}))
```

> **Проверка.** При старте из А в этом варианте должно быть 2 725 и 774 строки, 25 и 7 участников. Если один столбец вместо ожидаемых, выведи первую строку CSV и исправь `sep`. Запасной файл читается с запятой. Проверь четыре типа активности с обеих сторон. Если классы другие, сначала выясни их точные названия через `value_counts(dropna=False)`.

### Шаг 2. Зафиксируй вход и правила сравнения

Прогнозирую тип активности по 12 измерениям ускорения. Оси описывают движения в четырёх точках тела и доступны при прогнозировании. Время с запуска может отражать порядок этапов эксперимента. Анкетные поля могут описывать участника сильнее, чем движение. Поэтому для переносимости оставляю только датчики. Идентификатор нужен для разбиения и связи результата с человеком.

```python
X_train = train[FEATURES].apply(pd.to_numeric, errors="raise")
X_test = test[FEATURES].apply(pd.to_numeric, errors="raise")
y_train, y_test = train[TARGET], test[TARGET]
groups = train[ID]
assert not X_train.isna().all().any()
assert not np.isinf(X_train.to_numpy()).any() and not np.isinf(X_test.to_numpy()).any()

eda = X_train.fillna(X_train.median())
assert (eda.nunique() > 1).all(), "Проверь постоянные столбцы перед анализом"
print("Только для графиков и анализа:", eda.shape)
print("Пропусков до заполнения:", X_train.isna().sum().sum())
```

Для описательного анализа заполняю пропуски медианами обучающей части. Таблица `eda` используется только для оценки зависимостей. При обучении передаю `X_train` с исходными пропусками, чтобы в каждом цикле проверки вычислять собственные медианы.

| Что сравниваю | Метод | Что позволяет увидеть |
|---|---|---|
| Две оси | Корреляция Пирсона | Линейное изменение показаний и его направление. Чувствительна к пикам. |
| Две оси | Корреляция Спирмена | Монотонную связь по рангам, в том числе нелинейную. |
| Две оси | Коэффициент Кендалла τ-b | Согласованность порядка пар наблюдений с учётом совпадающих значений. |
| Ось и класс | Однофакторный ANOVA F | Насколько различия средних классов велики относительно разброса внутри классов. |
| Ось и класс | Взаимная информация | Зависимости, которые могут возникнуть и при сходных средних, например разные формы распределений. |

## 2.2. Связи между входными признаками

### Шаг 3. Покажи три матрицы и самые сильные пары

```python
methods = {"Пирсон": "pearson", "Спирмен": "spearman", "Кендалл": "kendall"}
fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
top_pairs = {}

for ax, (title, method) in zip(axes, methods.items()):
    corr = eda.corr(method=method)
    upper = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = corr.where(upper).stack()
    top_pairs[title] = pairs.loc[pairs.abs().nlargest(5).index]
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.index)
    ax.set_title(title)

fig.colorbar(im, ax=axes, shrink=0.72, label="Коэффициент связи")
plt.show()
for title, pairs in top_pairs.items():
    print(title)
    display(pairs.round(3).rename("Коэффициент").to_frame())
```

> **Как читать.** Красный цвет означает положительную связь, синий — отрицательную. Единицы на диагонали отражают сравнение признака с собой. Верхний треугольник исключает повтор пары в обратном порядке. Сортируем по модулю и сохраняем знак. Например, −0,8 означает более сильную обратную связь, чем +0,3 — прямую. Между разными методами сравнивай прежде всего знаки и состав лидеров.

### Шаг 4. Проверь ведущую пару на точечной диаграмме

```python
x, y = top_pairs["Пирсон"].index[0]
fig, ax = plt.subplots(figsize=(7, 4))
for label in sorted(CLASSES):
    rows = eda.loc[y_train == label]
    ax.scatter(rows[x], rows[y], s=10, alpha=0.4, label=label)
ax.set(xlabel=f"{x}, g", ylabel=f"{y}, g", title="Пара с наибольшим |r| Пирсона")
ax.legend(fontsize=8)
plt.show()
```

В этой обучающей выборке наиболее сильная по модулю линейная связь наблюдается между `lw_x` и `lw_y` (Пирсон −0,547). По Спирмену эта пара также первая (−0,585). При увеличении значения по одной оси запястья значение по другой в целом снижается. По Кендаллу первая пара — `la_x` и `la_y` (−0,396), а у осей запястья коэффициент равен −0,384. Направление связи у запястья совпадает по всем трём методам. Точной взаимозаменяемости измерений нет.

> **Если результаты отличаются.** Укажи конкретную пару и значение из первой строки каждой таблицы, назови направление. На графике посмотри, видна ли общая линия или отдельные облака разных классов. Сильная корреляция сама по себе не требует удаления одной из осей.

## 2.3. Связи с целевой переменной

### Шаг 5. Сравни два рейтинга

```python
f_scores, _ = f_classif(eda, y_train)
mi_scores = mutual_info_classif(eda, y_train, discrete_features=False, random_state=SEED)
scores = pd.DataFrame({"F": f_scores, "MI": mi_scores}, index=FEATURES)
scores["сумма рангов"] = scores.rank(ascending=False, method="average").sum(axis=1)
scores = scores.sort_values(["сумма рангов", "MI"], ascending=[True, False])
display(scores.round(3))

fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
for ax, column, color in zip(axes, ["F", "MI"], ["#145e7a", "#b65127"]):
    scores[column].sort_values().plot.barh(ax=ax, color=color)
    ax.set(xlabel=column, title={"F": "Различия средних", "MI": "Взаимная информация"}[column])
plt.show()
leaders = scores.index[:3].tolist()
print("Три лидера по сумме рангов:", leaders)
```

> **Расшифровка.** Значения F и MI имеют разные шкалы. Для каждого показателя первое место получает наибольшее значение. Сумма мест 1 + 2 = 3 лучше, чем 1 + 8 = 9. При равной сумме выше ставим ось с большей MI. Сравнивай признаки внутри столбца. F используется как описательный балл, поскольку повторные измерения людей зависимы.

### Шаг 6. Покажи, как различаются классы

```python
display(eda.groupby(y_train)[leaders].median().round(3))
fig, axes = plt.subplots(1, len(leaders), figsize=(13, 4), layout="constrained")
for ax, col in zip(np.atleast_1d(axes), leaders):
    labels = sorted(CLASSES)
    ax.boxplot([eda.loc[y_train == label, col] for label in labels], showfliers=False)
    ax.set_xticks(range(1, len(labels) + 1), labels, rotation=28, ha="right")
    ax.set(title=col, ylabel="Ускорение, g")
plt.show()
```

Наибольший F (1 357,358) и наибольшая взаимная информация (0,536) получены для `lw_y`. По сумме рангов следом идут `ra_y` и `lh_x`. У `lw_y` медианы при вождении и ходьбе составляют 0,277 и −1,121 g. У ходьбы и спуска (−1,020 g) они гораздо ближе. Поэтому для различения этих двух видов движения полезно оценить сочетания осей.

Линия внутри прямоугольника показывает медиану класса, границы прямоугольника — первый и третий квартили. Для читаемости крайние точки скрыты только на графике. В модели оставляю все 12 осей. Одномерные рейтинги не учитывают совместную работу признаков и не устанавливают причинную связь.

> **Что написать для другого варианта.** Назови лидера каждого метода, приведи его балл, три первых поля по сумме мест и сравни медианы одной оси у двух классов. Не заявляй о полном разделении, если распределения перекрываются.

## 2.4. Три классификатора и настройка параметров

### Шаг 7. Построй проверку по людям

Для каждого алгоритма сравниваю варианты параметров на одних и тех же пяти разбиениях train. В каждом цикле четыре части служат для обучения, оставшаяся — для валидации. Один участник целиком попадает в одну из частей. За пять циклов каждое наблюдение один раз становится валидационным. Отложенная выборка test в подборе не участвует.

```python
cv = GroupKFold(n_splits=5)
folds = list(cv.split(X_train, y_train, groups))
for i, (fit_idx, val_idx) in enumerate(folds, start=1):
    g_fit = set(groups.iloc[fit_idx])
    g_val = set(groups.iloc[val_idx])
    assert g_fit.isdisjoint(g_val)
    assert set(y_train.iloc[fit_idx]) == set(y_train.iloc[val_idx]) == CLASSES
    assert X_train.iloc[fit_idx].notna().any().all()
    print(i, "обучение", len(fit_idx), "валидация", len(val_idx), "общих людей", len(g_fit & g_val))
```

> **Проверка.** Получилось пять строк и пять нулей в последнем столбце. При меньшем числе участников уменьши `n_splits`, оставив минимум две части. Если пропадает класс, проверь таблицу `pd.crosstab(groups, y_train)` и возможность `StratifiedGroupKFold`. Валидация здесь уже есть в каждом цикле, дополнительно отрезать часть от test не нужно.

### Шаг 8. Задай сетки

| Модель | Почему подходит | Что подбираю |
|---|---|---|
| Логистическая регрессия | Даёт линейный ориентир для сравнения с нелинейными моделями. | `C` — обратная сила регуляризации. При меньшем C сильнее ограничиваются коэффициенты. |
| K ближайших соседей | Сходные положения и движения могут образовать локальные группы. | `n_neighbors` задаёт число соседей, `weights` — равные голоса или больший вес близких. |
| Случайный лес | Деревья учитывают нелинейные пороги и сочетания ускорений. | `max_depth` ограничивает глубину, `min_samples_leaf` — минимальное число записей в листе. |

```python
candidates = {
    "LogisticRegression": (
        LogisticRegression(max_iter=2000),
        {"model__C": [0.1, 1, 10]}
    ),
    "KNeighborsClassifier": (
        KNeighborsClassifier(),
        {"model__n_neighbors": [5, 15], "model__weights": ["uniform", "distance"]}
    ),
    "RandomForestClassifier": (
        RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
        {"model__max_depth": [10, None], "model__min_samples_leaf": [1, 3]}
    )
}
```

> **Разберись с именами.** В `model__C` слева от двух подчёркиваний стоит имя шага `model`, справа — имя параметра классификатора. В этой сетке 3 + 4 + 4 = 11 комбинаций. При пяти частях будет 55 проверочных обучений и ещё три переобучения лучших вариантов на всём train. Если билет требует другой алгоритм, замени и объект, и его сетку. Для ROC нужен `predict_proba` или непрерывная оценка `decision_function` с соответствующей адаптацией кода.

### Шаг 9. Запусти подбор

Основная метрика — F1 macro. Она усредняет F1 четырёх классов с одинаковым весом. Это важно для менее частого спуска по лестнице. Предобработка внутри `Pipeline` обучается заново на обучающей части каждого цикла. Стандартизация нужна для расстояний KNN и регуляризации линейной модели. Для леса оставляю исходный масштаб.

```python
models = {}
cv_rows = []
for name, (classifier, grid) in candidates.items():
    pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", "passthrough" if name == "RandomForestClassifier" else StandardScaler()),
        ("model", classifier)
    ])
    search = GridSearchCV(
        pipeline, grid, cv=folds, scoring="f1_macro",
        refit=True, n_jobs=1, error_score="raise"
    )
    search.fit(X_train, y_train)
    models[name] = search.best_estimator_
    cv_rows.append({
        "model": name,
        "params": str(search.best_params_),
        "cv_f1_macro": search.best_score_,
        "cv_std": search.cv_results_["std_test_score"][search.best_index_]
    })
    print(name, search.best_params_, round(search.best_score_, 4))

cv_table = pd.DataFrame(cv_rows).set_index("model")
display(cv_table.sort_values("cv_f1_macro", ascending=False).round(4))
```

> **Проверка.** У всех трёх моделей появились параметры и средний F1. `cv_std` — разброс оценок по пяти частям. У лучшего варианта каждого семейства уже вызван `fit` на всём train за счёт `refit=True`. Не вызывай `fit` на test. Если ноутбук занят, дождись смены `[*]` на номер. При ошибке имени параметра посмотри `pipeline.get_params().keys()`.

На групповой проверке средний F1 macro составил 0,6657 для логистической регрессии с C = 1 и 0,8472 для KNN с пятью соседями и весами по расстоянию. Наибольшее значение получил лес из 100 деревьев без ограничения глубины с минимальным размером листа 1. Его средний F1 macro равен 0,8816, стандартное отклонение по пяти частям — 0,0083.

## 2.5. Оценка на отложенных участниках

### Шаг 10. Посчитай метрики для всех моделей

В пункте 2.5 требуется сопоставить настроенные алгоритмы на test и выбрать лучший. Заранее фиксирую правило выбора — максимум F1 macro, при равенстве выше ставлю взвешенную точность. Учитываю, что после такого выбора test уже использован для сравнения моделей. Для независимой оценки победителя на новых людях понадобится ещё одна выборка.

Взвешенную точность (weighted accuracy) считаю как долю верных ответов с весом каждой строки `N / (K × n_c)`, где `n_c` — частота её истинного класса, `N` — число строк, `K` — число классов. Тогда каждый класс получает одинаковый суммарный вес. При такой схеме результат равен balanced accuracy, то есть среднему recall по классам. Дополнительно показываю обычную долю правильных ответов и F1 weighted с весами по частотам.

```python
weights = compute_sample_weight(class_weight="balanced", y=y_test)
rows = []
predictions = {}
for name, model in models.items():
    pred = model.predict(X_test)
    predictions[name] = pred
    weighted = accuracy_score(y_test, pred, sample_weight=weights)
    assert np.isclose(weighted, balanced_accuracy_score(y_test, pred))
    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "weighted_accuracy": weighted,
        "f1_macro": f1_score(y_test, pred, average="macro"),
        "f1_weighted": f1_score(y_test, pred, average="weighted")
    })

metrics = cv_table.join(pd.DataFrame(rows).set_index("model"))
metrics = metrics.sort_values(["f1_macro", "weighted_accuracy"], ascending=False)
winner = metrics.index[0]
best = models[winner]
best_pred = predictions[winner]
display(metrics.round(4))
print("Выбрана модель", winner)
```

> **Что не перепутать.** `cv_f1_macro` отвечает за параметры на train, `f1_macro` — за финальное сравнение на test. Если в твоём задании выдали свои веса, используй именно их для `sample_weight` и убери проверку равенства с balanced accuracy. Округление применяй только при выводе.

### Шаг 11. Найди слабый класс и характер ошибки

```python
order = best.classes_
print(classification_report(y_test, best_pred, labels=order, digits=3, zero_division=0))
fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
ConfusionMatrixDisplay.from_predictions(
    y_test, best_pred, labels=order, ax=ax, cmap="Blues", xticks_rotation=25, colorbar=False
)
ax.set(xlabel="Прогноз", ylabel="Истинная активность", title=winner)
plt.show()
```

> **Как объяснить на защите.** Строка матрицы — истинный класс, столбец — ответ модели. На диагонали верные ответы. Самое большое число вне диагонали показывает частую ошибку в штуках. Для сравнения разных по размеру классов смотри `recall`. Он отвечает на вопрос «Какую долю всех реальных спусков нашли?». `precision` отвечает на вопрос «Какая доля предсказанных спусков действительно была спуском?». F1 — гармоническое среднее этих двух величин.

### Шаг 12. Построй четыре ROC-кривые

Каждый класс по очереди считаю положительным, остальные объединяю в отрицательный класс. Для разных порогов вероятности строю зависимость доли обнаруженных положительных примеров (TPR) от доли ложных срабатываний среди отрицательных (FPR). Площадь под этой кривой — ROC-AUC.

```python
prob = best.predict_proba(X_test)
assert prob.shape == (len(y_test), len(order))
assert np.allclose(prob.sum(axis=1), 1)
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
aucs = {}
for j, label in enumerate(order):
    truth = (y_test == label).astype(int)
    fpr, tpr, _ = roc_curve(truth, prob[:, j])
    aucs[label] = roc_auc_score(truth, prob[:, j])
    ax.plot(fpr, tpr, label=f"{label} · AUC {aucs[label]:.3f}")

ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="Случайный порядок")
ax.set(xlabel="FPR", ylabel="TPR", title="ROC · каждый класс против остальных")
ax.legend(loc="lower right")
plt.show()
macro_auc = float(np.mean(list(aucs.values())))
print("ROC-AUC macro OvR:", round(macro_auc, 4))
```

> **Проверка.** В легенде четыре класса и пунктирная диагональ. Номер столбца вероятностей берётся строго из `best.classes_`. При передаче готовых строк из `predict` пороги менять невозможно. AUC около 0,5 соответствует почти случайному ранжированию, 1 — идеальному. Даже при высоком AUC возможны ошибки при выборе одного из четырёх классов.

На 774 наблюдениях семи новых участников случайный лес получил F1 macro 0,8973, взвешенную точность 0,8952 и F1 weighted 0,8975. У KNN выше обычная accuracy (0,9005 против 0,8979), но ниже F1 macro (0,8954). По заранее выбранному критерию сохраняю лес. Разрыв мал, поэтому на другой группе людей порядок может измениться.

Средняя ROC-AUC по четырём классам равна 0,9813. Лучше всего отделяется вождение (AUC 0,9998), слабее всего — ходьба (0,9644). При выборе одного ответа ниже всего полнота у прочей активности — 186 из 234, или 79,5 %. В 39 случаях её приняли за ходьбу. Для дальнейшего улучшения стоит проверить, поможет ли анализ соседних измерений во времени, если будут доступны непрерывные записи.

> **Сверка с примером.** Числа относятся к исходному комплекту из 4 000 строк при `SOURCE = "A"` и `SEED = 42`. Сверяй их по своим таблицам во всех пунктах. У `data_prep.csv` и синтетического набора результаты другие. Если меняется победитель, обнови абзац выше, итог С и подпись в презентации.

## 2.6. Сохранение и повторная загрузка

### Шаг 13. Подготовь передачу в приложение

```python
out = Path("result")
out.mkdir(exist_ok=True)
model_path = out / "model.joblib"
joblib.dump(best, model_path, compress=3)
loaded = joblib.load(model_path)
assert list(loaded.feature_names_in_) == FEATURES
assert np.array_equal(loaded.predict(X_test), best_pred)

example = test.groupby(TARGET, sort=True).head(3)[[ID, *FEATURES]].copy()
expected = loaded.predict(example[FEATURES])
example.to_csv(out / "example.csv", index=False)
print(model_path.resolve(), model_path.stat().st_size, "байт")
display(pd.DataFrame({ID: example[ID], "predict": expected}))
```

Сохраняю в бинарный файл всю цепочку предобработки и классификации. После повторной загрузки прогнозы для тестовой выборки совпали. Для демонстрации подготовлен файл с идентификатором и исходными ускорениями без правильных ответов.

> **Проверка.** Для приложения возьми `B/result/example.csv`, а не `predictions.csv`. В примере столбцов 13, среди них нет `activity`. Признаки не нужно стандартизировать вручную. Загружай через `joblib.load` только собственный файл. На машине запуска используй те же версии библиотек.

## 2.7. Отчёт и архив

### Шаг 14. Собери архив и проверь содержимое

```python
for name, part in [("train", train), ("test", test)]:
    part[[ID, *FEATURES, TARGET]].to_csv(out / f"{name}.csv", index=False)
metrics.rename_axis("model").reset_index().to_csv(out / "metrics.csv", index=False)
answers = pd.DataFrame({ID: test[ID], "predict": best_pred})
answers.to_csv(out / "predictions.csv", index=False)

files = ["train.csv", "test.csv", "metrics.csv", "example.csv", "predictions.csv", "model.joblib"]
with ZipFile("data.zip", "w", ZIP_DEFLATED) as archive:
    for name in files:
        archive.write(out / name, arcname=name)

with ZipFile("data.zip") as archive:
    assert archive.testzip() is None
    assert set(archive.namelist()) == set(files)
    for name in files:
        print(name, archive.getinfo(name).file_size, "байт")
    with archive.open("predictions.csv") as f:
        check = pd.read_csv(f, dtype={ID: "string"})
    assert list(check) == [ID, "predict"]
    assert check[ID].tolist() == test[ID].tolist()
    assert check["predict"].tolist() == best_pred.tolist()
print(Path("data.zip").resolve())
```

В архиве сохранены данные для повторного обучения, результаты сравнения и модель для приложения.

| Внутри `data.zip` | Содержание |
|---|---|
| `train.csv`, `test.csv` | Раздельные группы участников, их ID, 12 выбранных осей до заполнения внутри модели и истинная метка |
| `metrics.csv` | Настройки, оценки по валидации и результаты трёх моделей на test |
| `model.joblib` | Обученный конвейер победителя, включая обработку пропусков |
| `example.csv` | Небольшой вход для демонстрации в приложении |
| `predictions.csv` | Прогнозы на всём test в порядке его строк |

> **Перед сдачей.** Замени примеры выводов, проверь графики, три строки в таблице сравнения и шесть файлов в архиве. Сохрани выполненную тетрадку `Report_12.ipynb` с номером своего места отдельно от `B/data.zip`. Оставь `B/result` на месте до завершения модуля С.
