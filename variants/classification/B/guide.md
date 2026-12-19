# Модуль В. Вернут ли заказ

> Открой тетрадку в папке `B` того же варианта. Нужны `train.csv`, `test.csv` и `fields.json` из `A/result`. Не смешивай два варианта. При смене данных перезапусти ядро и выполни ячейки сверху.
>
> **Не успел закончить А, но выдали готовые train и test с ответами.** В первом блоке вместо чтения JSON укажи словарь вручную. В двух строках чтения замени `folder` на `Path("../input")`. Укажи имена из готовых таблиц. Если выдали один файл, сначала выполни 1.1–1.3, оставив только нужные поля. Из 1.6 нужна только первая ячейка, которая пишет две выборки и описание полей.
>
> ```python
> fields = {"key": "order_id", "target": "returned",
>           "numbers": ["price", "items", "total", "days"], "categories": ["category", "channel"]}
> ```

## 2.1. Признаки и ответ

```python
import json
from pathlib import Path
import pandas as pd

folder = Path("../A/result")
fields = json.loads((folder / "fields.json").read_text(encoding="utf-8"))
key = fields["key"]
target = fields["target"]
numbers = fields["numbers"]
categories = fields["categories"]
features = numbers + categories
print(key, features, target)
```

```python
types = {name: str for name in [key] + categories}
train = pd.read_csv(folder / "train.csv", dtype=types)
test = pd.read_csv(folder / "test.csv", dtype=types)
X_train, y_train = train[features], train[target]
X_test, y_test = test[features], test[target]
print(X_train.shape, X_test.shape)
train.head()
```

> Убедись, что в `features` нет идентификатора, правильного ответа и полей, известных только после события. Выбирай исходные признаки. В готовых `_prepared.csv` уже использованы все строки train, включая будущие валидационные.

Для линейных зависимостей между признаками использую коэффициент Пирсона. Для монотонных зависимостей сравню ранги по Спирмену и согласованность пар по Кендаллу. Для связи с ответом сопоставлю F-критерий для сравнения средних по классам и взаимную информацию, которая улавливает и нелинейную связь.

## 2.2. Связи между признаками

Для разведочного анализа заполняю пропуски и кодирую категории на обучающей части. Для сравнения моделей в 2.4 повторю обучение этих преобразований внутри каждого разбиения.

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
categorical = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore", sparse_output=False)
)

prep = ColumnTransformer([
    ("num", numeric, numbers),
    ("cat", categorical, categories)
], verbose_feature_names_out=False).set_output(transform="pandas")
```

```python
import matplotlib.pyplot as plt

data = prep.fit_transform(X_train)
data = data.loc[:, data.nunique() > 1]
data.head()
```

```python
import numpy as np

corr = {}
for method in ["pearson", "spearman", "kendall"]:
    matrix = data.corr(method=method)
    upper = np.triu(np.ones(matrix.shape, dtype=bool), k=1)
    corr[method] = matrix.where(upper).stack()

pairs = pd.DataFrame(corr)
pairs = pairs.loc[pairs["spearman"].abs().sort_values(ascending=False).index]
pairs.head(10).round(3)
```

```python
pairs.head(8).plot.barh(figsize=(9, 5), xlim=(-1, 1))
plt.axvline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.show()
```

> Верхний треугольник исключает повторы и диагональ. Индикаторы двух значений одного поля часто дают −1 по построению. Ищи связь между разными полями. Если всего один меняющийся столбец, пар нет, пропусти построение и поясни это в отчёте. На очень широкой таблице для графика выбери несколько осмысленных признаков до цикла.

```python
train[["price", "total"]].plot.scatter(x="price", y="total", alpha=0.4)
plt.show()
```

Сумма заказа растёт с ценой единицы товара. Коэффициент Пирсона равен 0,758. На графике несколько лучей, их наклон зависит от количества товаров.

> Замени `price` и `total` на два числа из своего набора. Приведи знак и величину коэффициента. Проверь, не вычисляется ли одно поле из другого.

## 2.3. Связь с ответом

```python
from sklearn.feature_selection import f_classif, mutual_info_classif

discrete = [name not in numbers for name in data.columns]
scores = pd.DataFrame(index=data.columns)
scores["F"] = f_classif(data, y_train)[0]
scores["MI"] = mutual_info_classif(data, y_train, discrete_features=discrete, random_state=42)
scores["rank"] = scores[["F", "MI"]].rank(ascending=False).sum(axis=1)
scores = scores.sort_values("rank")
scores.round(3)
```

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
top = scores.head(8).iloc[::-1]
top["F"].plot.barh(ax=axes[0], title="F")
top["MI"].plot.barh(ax=axes[1], title="Взаимная информация")
plt.show()
```

> У F и взаимной информации разные шкалы. Чтобы оба показателя влияли на результат, складываю места в двух рейтингах. Меньшая сумма лучше. Если бинарные индикаторы дополняют друг друга, обсуди исходный признак один раз. Сравнение показывает связь, но причинность из него не следует.

```python
pd.crosstab(train["category"], y_train, normalize="index").round(3)
```

> Для другой категории замени `category` на её исходное имя. Если наверху числовой признак, сравни медианы по классам следующей строкой.
>
> ```python
> train.groupby(target)[numbers].median()
> ```

По обоим показателям лидирует принадлежность к категории «одежда». В обучающей выборке возвращали 50,5 % заказов одежды, 16,5 % заказов книг и 12,8 % заказов техники. Сравнение долей учитывает разный размер групп.

## 2.4. Три модели и настройка

Логистическая регрессия даёт линейную границу между классами. Дерево решений делит выборку по порогам. Случайный лес усредняет вероятности нескольких деревьев, чтобы меньше зависеть от одного разбиения. Для каждого класса важны и полнота, и точность, поэтому выбираю по среднему F1 с равным весом классов.

```python
from sklearn.model_selection import StratifiedKFold

print(y_train.value_counts())
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

> Если самого редкого класса в train меньше пяти, уменьши `n_splits` до числа его примеров. Минимум два. Для одного примера кросс-валидация с этим классом в каждой части невозможна.
>
> **В А делил по людям или устройствам.** Вместо ячейки с `StratifiedKFold` возьми готовые пары индексов. Поставь число частей с учётом числа групп. При нескольких строках на человека одной стратификации по меткам недостаточно.
>
> ```python
> from sklearn.model_selection import StratifiedGroupKFold
>
> splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
> cv = list(splitter.split(X_train, y_train, groups=train[key]))
> for left, right in cv:
>     print(set(train[key].iloc[left]) & set(train[key].iloc[right]))
>     print(set(y_train.iloc[left]), set(y_train.iloc[right]))
> ```
>
> Жди пустое пересечение ID и полный набор классов в обеих частях. Если в начале ряда доступен только один класс, отодвинь первую временную границу, прежде чем учить классификатор.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

models = {
    "LogisticRegression": (LogisticRegression(max_iter=2000),
                           {"model__C": [0.1, 1, 10], "model__class_weight": [None, "balanced"]}),
    "DecisionTree": (DecisionTreeClassifier(random_state=42),
                     {"model__max_depth": [3, 6, None], "model__min_samples_leaf": [2, 8]}),
    "RandomForest": (RandomForestClassifier(n_estimators=80, random_state=42),
                     {"model__max_depth": [6, None], "model__min_samples_leaf": [1, 4]})
}
```

> `C` меняет силу регуляризации логистической регрессии. `balanced` даёт больший вес редким классам. Для дерева и леса подбираю глубину и минимальное число записей в листе. Если времени мало, сократи сетку до двух вариантов на модель.

```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

searches = {}
for name, (model, grid) in models.items():
    pipeline = Pipeline([("prep", prep), ("model", model)])
    search = GridSearchCV(pipeline, grid, cv=cv, scoring="f1_macro", error_score="raise")
    search.fit(X_train, y_train)
    searches[name] = search
    print(name, search.best_params_, round(search.best_score_, 4))
```

> `model__` указывает, к какому шагу относятся параметры. Каждая настройка проходит несколько проверок на валидационных строках внутри train. `GridSearchCV` сам переобучает лучшую конфигурацию на полном train. Отложенная выборка в подборе не участвует.

```python
winner = max(searches, key=lambda name: searches[name].best_score_)
best = searches[winner].best_estimator_
print(winner, searches[winner].best_params_)
```

## 2.5. Оценка на тесте

Зафиксирую победителя по среднему F1 macro на валидации. На тесте покажу все три модели. Для взвешенной точности каждому классу даю одинаковый суммарный вес.

```python
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_sample_weight

weights = compute_sample_weight("balanced", y_test)
rows = []
for name, search in searches.items():
    p = search.predict(X_test)
    rows.append({
        "model": name, "params": str(search.best_params_), "cv_f1": search.best_score_,
        "accuracy": accuracy_score(y_test, p),
        "weighted_accuracy": accuracy_score(y_test, p, sample_weight=weights),
        "f1_macro": f1_score(y_test, p, average="macro"),
        "f1_weighted": f1_score(y_test, p, average="weighted")
    })

metrics = pd.DataFrame(rows).sort_values("cv_f1", ascending=False)
metrics.round(4)
```

> Если условие задаёт конкретные веса, замени `weights`. Если требуют выбрать лучшую модель **именно по тесту**, выполни дополнительный блок перед `pred` и укажи, что тест использован для выбора. Для независимой оценки тогда нужна новая выборка.
>
> ```python
> winner = metrics.loc[metrics["f1_macro"].idxmax(), "model"]
> best = searches[winner].best_estimator_
> ```

```python
pred = best.predict(X_test)
print(winner)
print(classification_report(y_test, pred, zero_division=0))
ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues", xticks_rotation=30)
plt.show()
```

> Строка матрицы — факт, столбец — прогноз. Для класса «да» число в столбце «нет» показывает пропущенные возвраты. `recall` отвечает на вопрос, какую долю реальных возвратов нашли.

```python
from sklearn.metrics import roc_curve, roc_auc_score

proba = best.predict_proba(X_test)
auc = {}
for i, label in enumerate(best.classes_):
    truth = y_test == label
    if truth.nunique() < 2:
        print("Для ROC недостаточно примеров", label)
        continue
    fpr, tpr, _ = roc_curve(truth, proba[:, i])
    auc[label] = roc_auc_score(truth, proba[:, i])
    plt.plot(fpr, tpr, label=f"{label}, AUC = {auc[label]:.3f}")

plt.plot([0, 1], [0, 1], "--", color="grey")
plt.xlabel("Доля ложных срабатываний")
plt.ylabel("Доля обнаруженных примеров")
plt.legend()
plt.show()
print(auc)
```

> Для двух классов площади совпадут. Если нужна кривая только для «да», используй столбец `list(best.classes_).index("да")`. Для трёх и более классов этот же цикл сравнит каждый класс с остальными. Если какого-то класса нет в train или test, укажи ограничение и не выдавай среднее по оставшимся классам за общую ROC-AUC.

По среднему F1 macro на валидации выбрана логистическая регрессия (0,7367). На 180 отложенных заказах её F1 macro равен 0,7089, взвешенная точность — 0,6947, ROC-AUC — 0,8357. Из 51 возврата модель распознала 25. На тесте у леса F1 macro чуть выше (0,7185), но для выбора я заранее зафиксировал критерий по валидации.

## 2.6. Модель и пример для С

```python
import joblib

result = Path("result")
result.mkdir(exist_ok=True)
joblib.dump(best, result / "model.joblib", compress=3)
loaded = joblib.load(result / "model.joblib")
np.array_equal(loaded.predict(X_test), pred)
```

> Жди `True`. В файле сохранены заполнение пропусков, масштабирование, кодирование и сама модель. Загружай только свою модель в том же окружении.

```python
example = test[[key] + features].head(12)
example.to_csv(result / "example.csv", index=False)
example.head()
```

## 2.7. Отчёт и архив

```python
from zipfile import ZipFile, ZIP_DEFLATED

train.to_csv(result / "train.csv", index=False)
test.to_csv(result / "test.csv", index=False)
metrics.to_csv(result / "metrics.csv", index=False)
answers = test[[key]].copy()
answers["predict"] = pred
answers.to_csv(result / "predictions.csv", index=False)
(result / "fields.json").write_text(json.dumps(fields, ensure_ascii=False, indent=2), encoding="utf-8")
```

```python
files = ["train.csv", "test.csv", "metrics.csv", "predictions.csv",
         "model.joblib", "fields.json", "example.csv"]

with ZipFile("data.zip", "w", ZIP_DEFLATED) as archive:
    for name in files:
        archive.write(result / name, name)
    print(archive.namelist())
```

В архиве находятся выборки train и test, таблица качества `metrics.csv` и прогнозы `predictions.csv`. Для приложения подготовлены обученная модель `model.joblib`, описание полей `fields.json` и пример входных строк `example.csv` без правильных ответов.

> Сохрани графики и фактические выводы в своей тетрадке. Перед переходом в С проверь, что у тебя семь файлов в архиве и три последних есть в `B/result`.
