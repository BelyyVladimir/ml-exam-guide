# Модуль В. Определение вида активности

> Сохрани тетрадку в папке `B` под именем `Report_12.ipynb` со своим номером места. Если модуль А готов, начинай с первой ячейки. Если остался только архив А, распакуй из него `train.csv` и `test.csv` в `A/result`.
>
> Бери таблицы с ускорениями в исходных единицах. В `train_prepared.csv` пропуски уже заполнены с учётом всех строк train, включая те, которые будут служить для валидации. Ниже мы будем считать медианы заново на каждом разбиении.

## 2.1. Данные и методы анализа

```python
import pandas as pd

train = pd.read_csv("../A/result/train.csv", dtype={"subj_id": str})
test = pd.read_csv("../A/result/test.csv", dtype={"subj_id": str})
```

> **Если модуль А не готов**, замени только первую ячейку блоком ниже. Нужны выданные `data_prep.csv` и `labels.csv` из одного комплекта. Если у файла меток другое имя, исправь его в `read_csv`. В `data_prep.csv` разделитель — запятая. Порядок строк в двух файлах должен совпадать.
>
> ```python
> import pandas as pd
> from sklearn.model_selection import GroupShuffleSplit
>
> df = pd.read_csv("../input/data_prep.csv", dtype={"subj_id": str})
> labels = pd.read_csv("../input/labels.csv")
> df["activity"] = labels["activity"].to_numpy()
> df = df[df["activity"] != "ascending stairs"].drop_duplicates()
>
> split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
> train_idx, test_idx = next(split.split(df, groups=df["subj_id"]))
> train = df.iloc[train_idx].reset_index(drop=True)
> test = df.iloc[test_idx].reset_index(drop=True)
> ```
>
> Укажи в отчёте, что использовал готовые данные `data_prep.csv`. Начиная со следующей ячейки код одинаковый для обоих вариантов. Числа в примерах выводов ниже получены на данных из А, их нужно сверить со своими результатами.

```python
train.head()
```

```python
print(train.shape, test.shape)
print(train["subj_id"].nunique(), test["subj_id"].nunique())
print(set(train["subj_id"]) & set(test["subj_id"]))
```

```python
pd.DataFrame({
    "train": train["activity"].value_counts(),
    "test": test["activity"].value_counts()
})
```

> Пересечение участников должно быть пустым (`set()`). Если видишь ID, вернись к разделению по людям в А. В обеих колонках таблицы должны быть все четыре класса. Если класса нет в test, для него не получится построить ROC-кривую.

В обучающей выборке 2 725 наблюдений от 25 человек, в тестовой — 774 наблюдения от 7 других участников. Реже всего встречается спуск по лестнице.

Для классификации возьму показания четырёх датчиков по трём осям. Время с начала записи может подсказать порядок упражнений, а данные анкеты позволяют узнать человека. Эти поля исключу. По `subj_id` буду делить людей на группы при проверке моделей.

```python
features = [
    "lw_x", "lw_y", "lw_z",
    "lh_x", "lh_y", "lh_z",
    "la_x", "la_y", "la_z",
    "ra_x", "ra_y", "ra_z"
]

X_train = train[features]
X_test = test[features]
y_train = train["activity"]
y_test = test["activity"]
groups = train["subj_id"]
```

Для анализа связей заполню пропуски медианами по обучающей выборке. Исходный `X_train` оставлю для обучения.

```python
data = X_train.fillna(X_train.median())
```

| Метод | Что хочу выяснить |
|---|---|
| Пирсон | Насколько хорошо линейная зависимость описывает связь двух осей. |
| Спирмен | Растут или убывают показания одной оси при росте другой, даже если связь нелинейная. |
| Кендалл | Как часто при сравнении двух наблюдений порядок значений совпадает по обеим осям. |
| F-критерий ANOVA | Насколько сильно средние показания различаются между классами по сравнению с разбросом внутри классов. |
| Взаимная информация | Помогает ли значение признака различать классы, в том числе когда их средние близки. |

## 2.2. Связи между показаниями датчиков

```python
correlations = {
    "Пирсон": data.corr(method="pearson"),
    "Спирмен": data.corr(method="spearman"),
    "Кендалл": data.corr(method="kendall")
}
```

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")

for ax, (name, corr) in zip(axes, correlations.items()):
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(features)), features, rotation=90)
    ax.set_yticks(range(len(features)), features)
    ax.set_title(name)

fig.colorbar(image, ax=axes, shrink=0.75)
plt.show()
```

> Красный цвет показывает прямую связь, синий — обратную. На диагонали всегда единицы, там каждый признак сравнивается с самим собой. Достаточно взять пары над диагональю, чтобы не считать их дважды.

```python
import numpy as np

upper = np.triu(np.ones((len(features), len(features)), dtype=bool), k=1)

for name, corr in correlations.items():
    pairs = corr.where(upper).stack()
    print(name)
    print(pairs.loc[pairs.abs().nlargest(5).index].round(3))
```

По Пирсону и Спирмену сильнее всего связаны две оси левого запястья — `lw_x` и `lw_y`. Коэффициенты равны −0,547 и −0,585. По Кендаллу на первом месте `la_x` и `la_y` (−0,396), а у пары осей запястья коэффициент равен −0,384.

> На другом наборе подставь в следующую ячейку пару из первой строки таблицы Пирсона. Сравнивай силу связи по модулю. Например, −0,8 означает более сильную связь, чем +0,3.

```python
x, y = "lw_x", "lw_y"

plt.figure(figsize=(7, 4))
for label, rows in data.groupby(y_train):
    plt.scatter(rows[x], rows[y], s=10, alpha=0.4, label=label)

plt.xlabel(f"{x}, g")
plt.ylabel(f"{y}, g")
plt.legend()
plt.show()
```

При увеличении `lw_x` значение `lw_y` в целом снижается. При одном и том же значении по оси X показания по оси Y заметно различаются, поэтому оставлю в модели обе оси.

## 2.3. Связь признаков с видом активности

```python
from sklearn.feature_selection import f_classif, mutual_info_classif

scores = pd.DataFrame(index=features)
scores["F"] = f_classif(data, y_train)[0]
scores["MI"] = mutual_info_classif(data, y_train, random_state=42)
```

Показатели F и MI измеряются в разных шкалах. Сравню места признаков в двух рейтингах. Чем меньше сумма мест, тем выше признак в итоговой таблице. При равной сумме выберу признак с большей взаимной информацией.

```python
scores["Сумма мест"] = scores[["F", "MI"]].rank(ascending=False).sum(axis=1)
scores = scores.sort_values(["Сумма мест", "MI"], ascending=[True, False])
scores.round(3)
```

> `f_classif` возвращает F и p-значения. Для рейтинга нужен первый результат, поэтому стоит `[0]`. Измерения одного человека могут зависеть друг от друга. Здесь F помогает сравнить признаки, делать вывод о статистической значимости по этим строкам не стоит.

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
scores["F"].sort_values().plot.barh(ax=axes[0], title="ANOVA F")
scores["MI"].sort_values().plot.barh(ax=axes[1], title="Взаимная информация")
plt.show()
```

```python
leaders = scores.index[:3]
data.groupby(y_train)[leaders].median().round(3)
```

```python
labels = sorted(y_train.unique())
fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")

for ax, col in zip(axes, leaders):
    ax.boxplot([data.loc[y_train == label, col] for label in labels], showfliers=False)
    ax.set_xticks(range(1, len(labels) + 1), labels, rotation=30, ha="right")
    ax.set_title(col)
    ax.set_ylabel("Ускорение, g")

fig.suptitle("Распределение ускорений по видам активности")
plt.show()
```

> Линия внутри прямоугольника — медиана. Сравни её положение у разных классов, а точные значения возьми из таблицы. `showfliers=False` скрывает крайние точки только на рисунке.

Первое место по обоим показателям заняла ось `lw_y` (F = 1 357,358, MI = 0,536). Следом по сумме мест идут `ra_y` и `lh_x`. Медиана `lw_y` при вождении равна 0,277 g, при ходьбе — −1,121 g. У ходьбы и спуска (−1,020 g) медианы гораздо ближе. Чтобы различать похожие движения по сочетанию показаний, оставлю все 12 осей.

## 2.4. Выбор моделей и настройка параметров

Начну с логистической регрессии, чтобы оценить качество линейной модели. Затем проверю, насколько хорошо распознаётся движение по похожим наблюдениям с помощью KNN. Случайный лес позволит учесть сочетания порогов по разным осям.

Для подбора параметров разделю обучающую выборку на пять групп по участникам. Каждая группа по очереди служит для валидации. Сравню модели по F1 macro, чтобы редкий спуск по лестнице имел тот же вес, что и остальные классы.

```python
from sklearn.model_selection import GroupKFold, GridSearchCV

cv = GroupKFold(n_splits=5)

for fit_idx, val_idx in cv.split(X_train, y_train, groups):
    fit_ids = set(groups.iloc[fit_idx])
    val_ids = set(groups.iloc[val_idx])
    print(len(fit_ids), len(val_ids), fit_ids & val_ids)
```

> В каждой строке показано число людей на обучении, на валидации и пересечение двух групп. В этом варианте должно получиться пять строк `20 5 set()`. Если людей меньше пяти, уменьши `n_splits`. Минимум — две группы.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

models = {
    "LogisticRegression": LogisticRegression(max_iter=2000),
    "KNeighborsClassifier": KNeighborsClassifier(),
    "RandomForestClassifier": RandomForestClassifier(n_estimators=100, random_state=42)
}
```

```python
params = {
    "LogisticRegression": {"model__C": [0.1, 1, 10]},
    "KNeighborsClassifier": {
        "model__n_neighbors": [5, 15],
        "model__weights": ["uniform", "distance"]
    },
    "RandomForestClassifier": {
        "model__max_depth": [10, None],
        "model__min_samples_leaf": [1, 3]
    }
}
```

> В `model__C` слово `model` — имя шага в `Pipeline`. Два подчёркивания отделяют его от параметра. У регрессии меньшее `C` означает более сильную регуляризацию. У KNN меняются число соседей и вес их голосов. У леса — предельная глубина дерева и минимальное число записей в листе.

В каждом разбиении медианы для заполнения пропусков вычисляются только по обучающей части. Для KNN и логистической регрессии также стандартизирую признаки. Деревья делят данные по порогам, поэтому для леса сохраню исходный масштаб.

```python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

searches = {}

for name, model in models.items():
    scale = "passthrough" if name == "RandomForestClassifier" else StandardScaler()
    pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", scale),
        ("model", model)
    ])
    search = GridSearchCV(pipeline, params[name], cv=cv, scoring="f1_macro")
    search.fit(X_train, y_train, groups=groups)
    searches[name] = search
    print(name, search.best_params_, round(search.best_score_, 4))
```

> В сетках 3 + 4 + 4 = 11 комбинаций. Каждая проверяется на пяти разбиениях, так что ячейка может работать дольше остальных. Дождись трёх строк с параметрами. `GridSearchCV` сам обучит лучший вариант каждой модели на всём train. Для прогноза он доступен через `best_estimator_`.

На валидации логистическая регрессия с C = 1 получила F1 macro 0,6657. У KNN лучший результат (0,8472) дали пять соседей с весами по расстоянию. На первом месте случайный лес из 100 деревьев без ограничения глубины с минимальным размером листа 1. Его средний F1 macro равен 0,8816.

## 2.5. Оценка на тестовой выборке

Теперь сравню три настроенные модели на новых участниках. Выберу модель с наибольшим F1 macro. При равенстве сравню взвешенную точность.

В условии веса для weighted accuracy не заданы. Назначу каждой записи вес, обратно пропорциональный размеру её класса. Тогда каждый класс внесёт одинаковый вклад, а взвешенная точность совпадёт со средним значением полноты по классам.

```python
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

weights = compute_sample_weight("balanced", y_test)
results = []

for name, search in searches.items():
    pred = search.predict(X_test)
    results.append({
        "model": name,
        "params": search.best_params_,
        "cv_f1_macro": search.best_score_,
        "cv_std": search.cv_results_["std_test_score"][search.best_index_],
        "accuracy": accuracy_score(y_test, pred),
        "weighted_accuracy": accuracy_score(y_test, pred, sample_weight=weights),
        "f1_macro": f1_score(y_test, pred, average="macro"),
        "f1_weighted": f1_score(y_test, pred, average="weighted")
    })
```

```python
metrics = pd.DataFrame(results).set_index("model")
metrics = metrics.sort_values(["f1_macro", "weighted_accuracy"], ascending=False)
metrics.round(4)
```

> `cv_f1_macro` и `cv_std` — среднее и стандартное отклонение на пяти разбиениях train. Остальные метрики получены на test. В F1 weighted каждый класс учитывается пропорционально его частоте. Если в билете заданы конкретные веса для accuracy, подставь их в `sample_weight`.

На 774 тестовых наблюдениях у KNN выше обычная точность (0,9005 против 0,8979 у леса). По F1 macro немного лучше случайный лес (0,8973 против 0,8954). Выбираю лес. Его взвешенная точность равна 0,8952, F1 weighted — 0,8975. Для независимой проверки выбранной модели понадобятся данные других участников, так как эта выборка уже использована для сравнения.

```python
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

winner = metrics.index[0]
best = searches[winner].best_estimator_
best_pred = best.predict(X_test)

print(winner)
print(classification_report(y_test, best_pred, digits=3, zero_division=0))
```

```python
fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
ConfusionMatrixDisplay.from_predictions(
    y_test, best_pred, ax=ax, cmap="Blues", xticks_rotation=25, colorbar=False
)
ax.set(xlabel="Прогноз", ylabel="Истинная активность", title=winner)
plt.show()
```

> В строке матрицы — реальный класс, в столбце — прогноз. Для спуска `recall` отвечает на вопрос «Сколько настоящих спусков нашли?», а `precision` — «Сколько предсказанных спусков действительно были спусками?».

Самая низкая полнота у прочей активности. Из 234 записей модель правильно определила 186 (79,5 %), а 39 приняла за ходьбу.

Для ROC-кривых сравню каждый класс со всеми остальными. По мере изменения порога вероятности буду отслеживать долю распознанных примеров класса и долю ложных срабатываний.

```python
from sklearn.metrics import roc_curve, roc_auc_score

prob = best.predict_proba(X_test)
auc = {}

plt.figure(figsize=(8, 5))
for i, label in enumerate(best.classes_):
    truth = y_test == label
    fpr, tpr, _ = roc_curve(truth, prob[:, i])
    auc[label] = roc_auc_score(truth, prob[:, i])
    plt.plot(fpr, tpr, label=f"{label}, AUC = {auc[label]:.4f}")

plt.plot([0, 1], [0, 1], "--", color="grey")
plt.xlabel("Доля ложных срабатываний (FPR)")
plt.ylabel("Доля верно распознанных примеров (TPR)")
plt.legend()
plt.show()
```

```python
pd.Series(auc).mean()
```

Средняя ROC-AUC по четырём классам равна 0,9813. Лучше всего модель отделяет вождение от остальных занятий (0,9998), слабее всего — ходьбу (0,9644).

> Для ROC бери вероятности из `predict_proba`. Их столбцы идут в порядке `best.classes_`. На графике ожидаются четыре кривые и пунктирная диагональ случайного ранжирования. При работе с `data_prep.csv` в этом комплекте по F1 macro побеждает KNN (около 0,9191). Проверь выводы в 2.2–2.5 и название модели в С.

## 2.6. Сохранение модели

Сохраню модель вместе с заполнением пропусков и проверю, совпадают ли прогнозы после загрузки.

```python
from pathlib import Path
import joblib

Path("result").mkdir(exist_ok=True)
joblib.dump(best, "result/model.joblib", compress=3)
```

```python
loaded = joblib.load("result/model.joblib")
np.array_equal(loaded.predict(X_test), best_pred)
```

> Ожидается `True`. Загружай только свою модель. Для запуска приложения используй то же окружение, в котором обучал классификатор.

Для проверки приложения возьму по три наблюдения каждого класса. В файл запишу ID и показания датчиков без правильных ответов.

```python
example = test.groupby("activity").head(3)[["subj_id"] + features]
example.to_csv("result/example.csv", index=False)
example.shape
```

> Должно получиться `(12, 13)`. Для загрузки в С нужен `B/result/example.csv`. Обработка чисел уже сохранена в модели, второй раз масштабировать их не нужно.

## 2.7. Результаты и архив

```python
columns = ["subj_id"] + features + ["activity"]
train[columns].to_csv("result/train.csv", index=False)
test[columns].to_csv("result/test.csv", index=False)
metrics.to_csv("result/metrics.csv")

answers = pd.DataFrame({"subj_id": test["subj_id"], "predict": best_pred})
answers.to_csv("result/predictions.csv", index=False)
```

```python
from zipfile import ZipFile, ZIP_DEFLATED

files = ["train.csv", "test.csv", "metrics.csv", "example.csv", "predictions.csv", "model.joblib"]

with ZipFile("data.zip", "w", ZIP_DEFLATED) as archive:
    for name in files:
        archive.write("result/" + name, arcname=name)
    print(archive.namelist())
```

| Файлы в `data.zip` | Содержание |
|---|---|
| `train.csv` и `test.csv` | ID, 12 осей датчиков в исходных единицах и вид активности для обучения и теста |
| `metrics.csv` | Лучшие параметры и оценки трёх моделей |
| `model.joblib` | Выбранная модель с предобработкой |
| `example.csv` | Пример входного файла для приложения |
| `predictions.csv` | Прогнозы для каждой строки тестовой выборки |

> Проверь, что в списке шесть файлов. Сохрани тетрадку с графиками и выводами. Сдай `Report_12.ipynb` со своим номером места и `B/data.zip` отдельно. Папка `B/result` понадобится для модуля С.
