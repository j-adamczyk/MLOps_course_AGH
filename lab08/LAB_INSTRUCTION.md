# Laboratory 8 instruction

## Introduction

This lab covers monitoring ML models after deployment. A model that scored well on its test set keeps getting
new data, and the world that produces this data keeps changing: new topics appear, users change, and the way
we label data changes too. Nobody tells the model about it. Monitoring is how we find out, ideally before the
users do.

We will monitor a news topic classifier on real data from ten years of the HuffPost news site, the
[News Category Dataset](https://huggingface.co/datasets/heegyu/news-category-dataset) by R. Misra (CC BY 4.0).
We will train the model on articles from 2015-2016 and then put it "in production": articles from 2017-2022
arrive quarter by quarter. Nothing is simulated: the data contains a new topic (COVID-19), a shift in what the
site publishes, and changes in how the editors label articles. We will check data quality and data drift with
[Evidently](https://docs.evidentlyai.com/), detect drift in text embeddings and explain it, estimate the accuracy
of the model before the labels arrive, and detect drops in accuracy once they do.

To set up the environment, run `uv sync` and activate the virtual environment:

```bash
uv sync
source .venv/bin/activate
```

On Linux, PyTorch from PyPI includes CUDA libraries, so the first `uv sync` downloads a few GB. The dataset
(87 MB) and the embedding model (31 MB) are downloaded on first use. The optional section on explaining drift
with a small language model uses the [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) model (1.5 GB).
Everything runs on CPU.

```python
import warnings

import numpy as np
import pandas as pd
import torch

# gets rid of irritating warnings
warnings.filterwarnings("ignore")

# a fixed number of threads keeps the computer responsive
torch.set_num_threads(4)
```

## What can we monitor?

When a request comes, the model gets an input and returns a prediction. At this moment, we know the input (the
text, its length, its author), the prediction and the confidence of the model. The true label comes later, if
at all: editors assign a category to an article, a customer returns a product, a loan defaults after months.
This gap is the **label delay**, and it shapes everything in monitoring:

- inputs: data quality and data drift, available immediately
- predictions: the distribution of predicted classes and the confidence of the model, available immediately
- performance: accuracy, F1 and other metrics, only after the labels arrive, and only for the labeled part
  of the data

![Timeline of one prediction: the input, the prediction and its confidence are known immediately, so data quality, data drift and prediction drift can be monitored right away; the label arrives weeks later, and only then can the performance be measured](images/label_delay.svg)

Most of this lab is about what we can learn before the labels arrive, and how far we can trust it.

### The data and the model

Let's load the dataset. Each article has a headline, a short description, authors, a date and a category
assigned by the editors.

```python
from datasets import load_dataset

news = load_dataset("heegyu/news-category-dataset", split="train").to_pandas()
news["date"] = pd.to_datetime(news["date"])
news["quarter"] = news["date"].dt.to_period("Q").astype(str)
# a few articles appear twice under the same link
news = news.drop_duplicates("link").sort_values("date", ignore_index=True)
news["text"] = news["headline"] + ". " + news["short_description"]
news[["date", "category", "headline", "short_description", "authors"]].tail()
```

```python
news.groupby(news["date"].dt.year).size()
```

Note that from 2018 on, the dataset contains far fewer articles per year: it is a sample of the site, not all
of it. Production batches from 2019 on have about 500 articles per quarter.

We train the model on 2015-2016. A random 20% of this period is the **reference data**: data that the model
did not see in training, but that comes from the same distribution. It defines what "normal" looks like: we
compare production batches with it, and we use it to calibrate the model and to set thresholds.

```python
from sklearn.model_selection import train_test_split

history = news[(news["date"] >= "2015-01-01") & (news["date"] < "2017-01-01")]
production = news[news["date"] >= "2017-01-01"].reset_index(drop=True)
train, reference = train_test_split(history, test_size=0.2, stratify=history["category"], random_state=0)
reference = reference.reset_index(drop=True)
print(f"train: {len(train)}, reference: {len(reference)}, production: {len(production)}")
```

To turn texts into vectors, we use [potion-base-8M](https://huggingface.co/minishlab/potion-base-8M), a
[static embedding model](https://huggingface.co/blog/static-embeddings). Each token has a fixed vector, and a
text is the average of its token vectors, without any transformer layers. This makes it about a hundred times
faster than a transformer encoder on CPU, at the cost of some quality. For monitoring, where we may want to
embed every request, this trade-off is often the right one.

```python
import time

from sentence_transformers import SentenceTransformer

encoder = SentenceTransformer("minishlab/potion-base-8M")

start = time.perf_counter()
X_train = encoder.encode(train["text"].tolist())
X_reference = encoder.encode(reference["text"].tolist())
X_production = encoder.encode(production["text"].tolist())
print(f"{len(train) + len(reference) + len(production)} texts in {time.perf_counter() - start:.1f} s")
print("embedding size:", X_train.shape[1])
```

The model is a logistic regression on the embeddings, predicting one of the categories used in 2015-2016.

```python
from sklearn.linear_model import LogisticRegression

classifier = LogisticRegression(C=10, max_iter=2000)
classifier.fit(X_train, train["category"])

reference_accuracy = (classifier.predict(X_reference) == reference["category"]).mean()
print(f"{len(classifier.classes_)} classes, reference accuracy: {reference_accuracy:.3f}")
```

About 60% accuracy for 30 classes is reasonable here: many categories overlap, e.g. WOMEN and QUEER VOICES, or
POLITICS and THE WORLDPOST. The model is deployed, and every production article gets a prediction and a
confidence. The labels are put aside: in production, we would not have them yet.

```python
def predict(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probabilities = classifier.predict_proba(X)
    return classifier.classes_[probabilities.argmax(axis=1)], probabilities.max(axis=1)


reference["prediction"], reference["confidence"] = predict(X_reference)
production["prediction"], production["confidence"] = predict(X_production)

# labels arrive later, we keep them aside until the section about performance
production_labels = production.pop("category")
production[["date", "quarter", "headline", "prediction", "confidence"]].head()
```

## Data quality

Before looking for subtle changes, we check that the data is valid at all: the batch is not empty, there are
no duplicates, required fields are not missing, values are in a sensible range. Broken data pipelines are the
most common cause of production incidents, and these checks are cheap.

For monitoring, we describe each article with a few features: the texts themselves, their lengths, and the
prediction with its confidence.

```python
def batch_features(df: pd.DataFrame) -> pd.DataFrame:
    # an empty string is a missing value for monitoring, not a valid text
    features = df[["headline", "short_description", "authors"]].replace(r"^\s*$", np.nan, regex=True)
    features["headline_words"] = df["headline"].str.split().str.len()
    features["description_words"] = df["short_description"].str.split().str.len()
    features["prediction"] = df["prediction"]
    features["confidence"] = df["confidence"]
    return features.reset_index(drop=True)
```

The simplest checks take a few lines of Pandas:

```python
batch = production[production["quarter"] == "2019Q2"]
features = batch_features(batch)
print("rows:", len(features))
print("missing:", features.isna().mean().round(3).to_dict())
print("duplicated headlines:", features["headline"].duplicated().sum())
```

This works for one batch, but a monitoring system needs more:

- thresholds that turn numbers into pass/fail decisions, often based on the reference data
- the same checks for every batch, with results stored over time
- readable reports for people, and machine-readable results for alerts

[Evidently](https://docs.evidentlyai.com/) provides all of this. We describe the roles of columns with a
`DataDefinition`, wrap a DataFrame in a `Dataset`, and run a `Report` with a list of metrics. Each metric can
have tests: conditions like `eq(0)` or `lte(0.05)` that check the metric value. Note that `run()` takes the
current batch first and the reference data second.

```python
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import DuplicatedRowCount, MissingValueCount, RowCount
from evidently.tests import eq, gte, lte

definition = DataDefinition(
    text_columns=["headline", "short_description", "authors"],
    numerical_columns=["headline_words", "description_words", "confidence"],
    categorical_columns=["prediction"],
)


def to_dataset(df: pd.DataFrame) -> Dataset:
    return Dataset.from_pandas(batch_features(df), data_definition=definition)


reference_dataset = to_dataset(reference)

quality_report = Report(
    [
        RowCount(tests=[gte(300)]),
        DuplicatedRowCount(tests=[eq(0)]),
        MissingValueCount(column="short_description", share_tests=[lte(0.05)]),
        MissingValueCount(column="authors", share_tests=[lte(0.1)]),
    ],
    include_tests=True,
)
snapshot = quality_report.run(to_dataset(batch), reference_dataset)
snapshot
```

The result of a run is a snapshot. In Jupyter, it renders as an interactive report. In code, we read the same
results as a dictionary, e.g. to send an alert when a test fails:

```python
from evidently.core.report import Snapshot


def test_results(snapshot: Snapshot) -> dict[str, str]:
    return {test["name"]: test["status"].value for test in snapshot.dict()["tests"]}


test_results(snapshot)
```

#### Exercise 1 (3 points)

Build a data quality test suite for incoming batches and run it for every quarter.

1. Keep the four tests above and add value tests for the numerical features: the mean and the 0.9 quantile of
   `headline_words` and `description_words`, and the mean `confidence`. Set the thresholds from the reference
   data, e.g. the reference value ± 20%, not from production. Tip: `MeanValue`, `QuantileValue`, see
   [all metrics](https://docs.evidentlyai.com/metrics/all_metrics).
2. Run the suite for every quarter in `production` and collect the results into a DataFrame, with quarters as
   rows and tests as columns.
3. Which quarters fail which tests? Which failures are data problems, and which only show that the data has
   changed?

```python
```

// comment here

---

## Data drift

Quality checks catch broken data. **Data drift** is subtler: every value is valid, but the distribution of
values changes. In our data, headlines get longer over the years, descriptions change length, and the mix of
topics changes. Drift may or may not hurt the model, but it means the model works on data it was not trained
on, so we want to know about it.

### Statistical tests and distances

For each feature, we compare its distribution in the reference data and in the current batch. There are two
kinds of tools:

- statistical tests, e.g. [Kolmogorov-Smirnov](https://en.wikipedia.org/wiki/Kolmogorov%E2%80%93Smirnov_test)
  (KS) for numerical features and chi-squared for categorical ones, answer "could both samples come from the
  same distribution?" with a p-value
- distances, e.g. Wasserstein for numerical features, Jensen-Shannon or
  [Population Stability Index](https://www.listendata.com/2015/05/population-stability-index.html) (PSI) for
  categorical ones, answer "how different are the distributions?"

Let's compare the number of words in headlines: two halves of the reference data, which come from the same
distribution, and the reference data with the articles from 2017Q1, all of them and a sample of 100.

```python
from scipy.stats import ks_2samp, wasserstein_distance

reference_features = batch_features(reference)


def compare(reference_values: pd.Series, current_values: pd.Series) -> str:
    p_value = ks_2samp(reference_values, current_values).pvalue
    # normed by the reference standard deviation, so that the threshold does not depend on units
    distance = wasserstein_distance(reference_values, current_values) / reference_values.std()
    return f"n={len(current_values)}, KS p-value: {p_value:.2g}, normed Wasserstein: {distance:.3f}"


half_a, half_b = train_test_split(reference_features["headline_words"], test_size=0.5, random_state=0)
current = batch_features(production[production["quarter"] == "2017Q1"])["headline_words"]
print("reference halves:    ", compare(half_a, half_b))
print("2017Q1, all articles:", compare(reference_features["headline_words"], current))
print("2017Q1, 100 articles:", compare(reference_features["headline_words"], current.sample(100, random_state=0)))
```

The distance is similar for all articles and for 100 of them, while the p-value changes by dozens of orders of
magnitude. The p-value measures how sure we are that there is a difference, not how large it is, so with
thousands of rows, a test finds even a tiny difference "significant". This is why Evidently
[by default](https://docs.evidentlyai.com/metrics/explainer_drift) uses tests only for small reference data:

- reference data up to 1000 rows: KS test for numerical columns, chi-squared for categorical ones, drift when
  the p-value is below 0.05
- larger reference data: normed Wasserstein distance for numerical columns, Jensen-Shannon distance for
  categorical ones, drift when the distance is at least 0.1
- text columns: a domain classifier, which we will see in the next section
- the whole dataset drifts when at least half of the columns drift

There is one more trap. Monitoring runs many tests: every feature, every batch. Even without any drift, 5% of
tests at the 0.05 level raise an alarm, and people quickly learn to ignore such alarms. Let's run tests on
windows sampled from the reference data itself, where there is no drift by construction:

```python
from scipy.stats import false_discovery_control

rng = np.random.default_rng(0)
columns = ["headline_words", "description_words", "confidence"]
p_values = []
for _ in range(20):
    window = reference_features.sample(500, random_state=int(rng.integers(1_000_000)))
    p_values += [ks_2samp(reference_features[column], window[column]).pvalue for column in columns]

p_values = np.array(p_values)
print(f"{len(p_values)} tests, alarms at 0.05: {(p_values < 0.05).sum()}")
print(f"alarms after Benjamini-Hochberg correction: {(false_discovery_control(p_values) < 0.05).sum()}")
```

The [Benjamini-Hochberg](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html)
correction adjusts p-values for the number of tests, controlling the share of false alarms among all alarms.

### Monitoring over time

A single report shows one batch. Monitoring is about the history: how the metrics change from batch to batch.
Evidently stores snapshots in a workspace, a local directory, and shows them on dashboards in a web UI. We run
a drift report for every quarter, with the date of the quarter as its timestamp.

```python
import shutil

from evidently.presets import DataDriftPreset
from evidently.ui.workspace import Workspace

# start from an empty workspace, so that running the cell again does not duplicate runs
shutil.rmtree("monitoring_workspace", ignore_errors=True)
workspace = Workspace.create("monitoring_workspace")
project = workspace.create_project("News classifier")

drift_columns = ["headline_words", "description_words", "confidence", "prediction"]
for quarter, batch in production.groupby("quarter"):
    report = Report([DataDriftPreset(columns=drift_columns)])
    timestamp = pd.Period(quarter).start_time.to_pydatetime()
    workspace.add_run(project.id, report.run(to_dataset(batch), reference_dataset, timestamp=timestamp))
```

A dashboard is a list of panels, and each panel plots a metric from all snapshots in the project:

```python
from evidently.sdk.panels import PanelMetric, line_plot_panel

project.dashboard.add_panel(
    line_plot_panel(
        title="Share of drifted columns",
        values=[PanelMetric(metric="DriftedColumnsCount", metric_labels={"value_type": "share"}, legend="share")],
    )
)
```

Start the UI in a terminal, in the lab directory, and open [http://localhost:8000](http://localhost:8000):

```bash
evidently ui --workspace monitoring_workspace
```

#### Exercise 2 (3 points)

Extend the monitoring dashboard and read it.

1. Add a panel with the drift score of every column in `drift_columns`, one line per column. Tip:
   `PanelMetric(metric="ValueDrift", metric_labels={"column": ...})`, and the
   [dashboard docs](https://docs.evidentlyai.com/docs/platform/dashboard_add_panels).
2. Add a panel with the mean `confidence` per quarter. Tip: the panel can only show metrics that the reports
   compute, so add `MeanValue(column="confidence")` to the reports and run them again.
3. Open the UI. Since which quarter do the predictions drift? Does the confidence go up or down, and what could
   this mean for the accuracy?

```python
```

// comment here

---

## Text and embedding drift

Features like text length are easy to monitor, but they miss what texts are about. A new topic can appear
without changing the length of headlines at all. To compare the content of texts, we use their embeddings.

### Domain classifier

Comparing distributions in a 256-dimensional space is hard. A practical trick turns it into a classification
problem: label reference examples 0, current examples 1, and train a classifier to tell them apart. If the two
sets come from the same distribution, the classifier cannot do better than chance, and its ROC AUC is about
0.5. The more the classifier can separate them, the stronger the drift. This is a **domain classifier**, and it
works for any data that we can turn into features.

```python
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict


def domain_classifier_auc(X_reference: np.ndarray, X_current: np.ndarray, n: int = 1000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    # the same number of examples from both sides, so that AUC 0.5 means "indistinguishable"
    n = min(n, len(X_reference), len(X_current))
    X = np.vstack(
        [
            X_reference[rng.choice(len(X_reference), n, replace=False)],
            X_current[rng.choice(len(X_current), n, replace=False)],
        ]
    )
    y = np.r_[np.zeros(n), np.ones(n)]
    # out-of-fold predictions, so that the classifier is not evaluated on its training data
    probabilities = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=5, method="predict_proba")
    return roc_auc_score(y, probabilities[:, 1])


print("reference vs reference:", round(domain_classifier_auc(X_reference[:5000], X_reference[5000:]), 3))
quarters = production["quarter"].to_numpy()
domain_auc = pd.Series(
    {
        quarter: domain_classifier_auc(X_reference, X_production[quarters == quarter])
        for quarter in sorted(set(quarters))
    }
)
domain_auc.round(3)
```

Note that the content drifts already in 2017, and keeps drifting. In a news site, this is expected: topics
change every week. Drift alone does not tell whether the model got worse. We will come back to this when the
labels arrive.

Evidently uses the same idea for text columns, with a classifier on TF-IDF features. Its results also show
the words that separate the two sets best:

```python
from evidently.metrics import ValueDrift

batch = production[production["quarter"] == "2020Q2"]
Report([ValueDrift(column="headline")]).run(to_dataset(batch), reference_dataset)
```

### Explaining drift

A drift alert says that something changed. The next question is always: what? Reading hundreds of headlines
does not scale, but we can narrow them down in three steps:

1. Detect: cluster the embeddings of both periods together, and find clusters whose share grew.
2. Explain: read a few examples from such a cluster, and name the topic.
3. Verify: check the name on data from both periods, e.g. count the headlines that mention it, and compare the
   shares.

The last step matters: a name chosen from 8 examples can easily be wrong or too narrow, so we check it on data
we did not read.

Let's compare 2019 with 2020:

```python
from sklearn.cluster import KMeans

years = production["date"].dt.year.to_numpy()
in_window = np.isin(years, [2019, 2020])
window = production[in_window].assign(year=years[in_window]).reset_index(drop=True)
clusters = KMeans(n_clusters=12, n_init=10, random_state=0).fit_predict(X_production[in_window])

share = pd.crosstab(clusters, window["year"], normalize="columns")
share["change"] = share[2020] - share[2019]
share.sort_values("change", ascending=False).round(3).head()
```

```python
grown = share["change"].idxmax()
examples = window[(clusters == grown) & (window["year"] == 2020)]["headline"].sample(8, random_state=0).tolist()
contrast = window[window["year"] == 2019]["headline"].sample(8, random_state=0).tolist()
examples
```

#### Exercise 3 (3 points)

Explain the drift between 2019 and 2020, and check the explanation on the data.

1. Read the `examples` from the grown cluster and the `contrast` headlines from 2019. Name the topic of the
   cluster in a few words, and choose 2-5 keywords that headlines about it would contain.
2. Compute the share of headlines that contain at least one of the keywords, separately for 2019 and 2020.
   Tip: `window["headline"].str.lower().str.contains("first|second")`.
3. Is the topic really more common in 2020? Read 5 headlines from 2020 that contain a keyword, and 5 headlines
   from the grown cluster in 2020 that do not. What does a keyword check miss?

```python
```

// comment here

---

### Explaining drift with a small language model (optional)

Reading examples and choosing keywords works for one cluster, but not for every cluster of every week. A small
language model (SLM) can do both steps: name the topic from a few examples, and answer for random articles
from both periods whether each is about this topic. An SLM writes a plausible name for anything, so the
verification on data it has not seen is just as important as before.

![Explaining drift: embeddings of 2019 and 2020 articles are clustered together, the cluster whose share grew is found, a small language model names it from a few examples, and the name is verified by asking the model about random articles from both years](images/explain_drift.svg)

We use [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), a small language model that runs on CPU, with two
helpers: `chat()` generates a short answer, and `yes_probability()` reads the probabilities of the tokens
"Yes" and "No" after a question, without generating anything. The second one is fast and gives a number
instead of free text, which is what we need for verification.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

slm_name = "Qwen/Qwen3-0.6B"
slm_tokenizer = AutoTokenizer.from_pretrained(slm_name)
slm = AutoModelForCausalLM.from_pretrained(slm_name).eval()
yes_no_ids = [slm_tokenizer.encode(word, add_special_tokens=False)[0] for word in ("Yes", "No")]


def chat_inputs(prompt: str) -> dict[str, torch.Tensor]:
    messages = [{"role": "user", "content": prompt}]
    # thinking is off: we want a short, direct answer
    text = slm_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return slm_tokenizer(text, return_tensors="pt")


def chat(prompt: str, max_new_tokens: int = 20) -> str:
    inputs = chat_inputs(prompt)
    with torch.inference_mode():
        output = slm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return slm_tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def yes_probability(prompt: str) -> float:
    with torch.inference_mode():
        logits = slm(**chat_inputs(prompt)).logits[0, -1, yes_no_ids]
    return torch.softmax(logits, dim=0)[0].item()


print(chat("In one sentence, what is a news topic classifier?", max_new_tokens=40))
```

#### Exercise 4 (optional)

Let the SLM name the grown cluster, and verify the name.

1. Implement `name_cluster()`: a prompt with the `examples` from the grown cluster, asking for a topic name in a
   few words. Tip: add the `contrast` headlines from 2019 and ask what the first group is about that the second
   is not.
2. Implement `topic_share()`: the share of headlines for which `yes_probability()` of a question like "Is this
   headline about {topic}?" is above 0.5. Tip: small models are sensitive to the wording and the order of the
   prompt; put the headline first, say when to answer No, and check the share on a few 2019 headlines.
3. Compute `topic_share()` for 150 random headlines from 2019 and 150 from 2020, and compare it with your keyword
   shares from Exercise 3. Read 5 headlines marked "Yes" in 2020. Would you put this explanation in a report for
   your team?

Bonus exercise, no points for it, do this if you want to.

```python
def name_cluster(examples: list[str], contrast: list[str]) -> str:
    ...


def topic_share(headlines: list[str], topic: str) -> float:
    ...
```

// comment here

---

## Model performance without labels

So far, we watched the inputs. What we really care about is the accuracy of the model, and in production we do
not know it until the labels arrive. Can we estimate it from the predictions alone?

The answer depends on what changed. There are three basic kinds of change, depending on which part of the joint
distribution of inputs X and labels Y moves:

- data drift (covariate shift): P(X) changes, P(Y|X) stays the same, e.g. more articles about a topic
- **label shift**: P(Y) changes, P(X|Y) stays the same, e.g. the site publishes more politics, but politics
  articles look as before
- **concept drift**: P(Y|X) changes, the same input should now get a different label, e.g. the editors change
  the categories

![Three kinds of change: under data drift the inputs move but the decision boundary stays valid, under label shift the class proportions change, under concept drift the same inputs get different labels; input drift tests see the first, prediction histograms see the second, and only labels reveal the third](images/three_shifts.svg)

### Estimating accuracy from confidence

The simplest estimate is the **average confidence** (AC): the mean of the highest predicted probability. If the
model says 0.8 for an article, it should be right in 80% of such cases, so the mean confidence is the expected
accuracy. This holds only for a calibrated model, so first we check calibration on the reference data. A
common fix for multiclass models is **temperature scaling**: dividing the logits by a single number T, fitted
on the reference data.

```python
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

logits_reference = classifier.decision_function(X_reference)
label_index = np.searchsorted(classifier.classes_, reference["category"])


def negative_log_likelihood(temperature: float) -> float:
    log_probabilities = log_softmax(logits_reference / temperature, axis=1)
    return -log_probabilities[np.arange(len(label_index)), label_index].mean()


temperature = minimize_scalar(negative_log_likelihood, bounds=(0.05, 20), method="bounded").x
calibrated_reference = softmax(logits_reference / temperature, axis=1).max(axis=1)
print(f"temperature: {temperature:.2f}")
print(f"reference accuracy: {reference_accuracy:.3f}, AC: {reference['confidence'].mean():.3f}, "
      f"calibrated AC: {calibrated_reference.mean():.3f}")
```

The mean of calibrated confidences is what [NannyML](https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html)
calls confidence-based performance estimation (CBPE) for accuracy. Let's estimate the accuracy of every
production quarter, without any labels:

```python
production["calibrated_confidence"] = softmax(
    classifier.decision_function(X_production) / temperature, axis=1
).max(axis=1)
estimates = production.groupby("quarter").agg(
    n=("confidence", "size"), AC=("confidence", "mean"), CBPE=("calibrated_confidence", "mean")
)
estimates.round(3)
```

The estimates say that the model works roughly as well as on the reference data, in every quarter. Now, the
labels arrive. Let's compute the realized accuracy:

```python
import matplotlib.pyplot as plt

production["correct"] = production["prediction"] == production_labels
estimates["realized"] = production.groupby("quarter")["correct"].mean()

ax = estimates[["AC", "CBPE", "realized"]].plot(figsize=(10, 4), marker="o", rot=45)
ax.axhline(reference_accuracy, color="gray", linestyle="--", label="reference accuracy")
ax.set_ylabel("accuracy")
ax.legend()
plt.show()
```

In several quarters, the realized accuracy drops to 10-25%, while the estimates stay around 60%. The model is
just as confident as before, and wrong. Confidence-based estimates assume that P(Y|X) does not change, and they
cannot see a change that only the labels reveal.

### Label shift

Under label shift, the class proportions change. The histogram of predictions shows it, but it is biased by
the errors of the model: if the model predicts POLITICS for 11% of non-political articles, the predicted share
of POLITICS is too high whenever there is little politics, and too low whenever there is a lot of it.
**Black box shift estimation** (BBSE) corrects for this with the error rates measured on the reference data.
For one class, with the true positive rate TPR and the false positive rate FPR of predicting it, the predicted
share q and the true share p are related by:

```text
q = TPR * p + FPR * (1 - p)    =>    p = (q - FPR) / (TPR - FPR)
```

It assumes that the articles of each class look as they did in the reference data, i.e. that P(X|Y) does not
change. See [Lipton et al. (2018)](https://proceedings.mlr.press/v80/lipton18a.html) for the multiclass version.
Let's correct the predicted share of POLITICS in every quarter:

```python
# error rates of predicting POLITICS, measured on the reference data
is_politics = reference["category"].to_numpy() == "POLITICS"
predicted_politics = reference["prediction"].to_numpy() == "POLITICS"
tpr = predicted_politics[is_politics].mean()
fpr = predicted_politics[~is_politics].mean()
print(f"POLITICS on reference data: share {is_politics.mean():.3f}, TPR {tpr:.3f}, FPR {fpr:.3f}")

politics = pd.DataFrame(
    {
        "predicted": (production["prediction"] == "POLITICS").groupby(production["quarter"]).mean(),
        "true": (production_labels == "POLITICS").groupby(production["quarter"]).mean(),
    }
)
politics["BBSE"] = ((politics["predicted"] - fpr) / (tpr - fpr)).clip(0, 1)
politics.round(3)
```

In 2017Q4-2018Q2, BBSE corrects the predicted share of POLITICS from 0.37 to the true 0.35. It misses where its
assumption breaks: in 2017Q1, political articles look different than in the reference period, and in some later
quarters for a reason we will find in the next exercise.

#### Exercise 5 (3 points)

Find out why the estimates fail in some quarters.

1. For every quarter, compute the share of articles whose label is a class that the model knows, and add it to
   `estimates`. Tip: `production_labels.isin(classifier.classes_)`.
2. Plot it together with CBPE and the realized accuracy.
3. Look at the most common labels in the quarters where CBPE fails. Which kind of change from the figure above
   is it, and why can't a confidence-based estimate see it?

```python
```

// comment here

---

## Concept drift with delayed labels

Once labels arrive, we check them like any other data. A label that the model has never seen is a strong sign
that the labeling has changed:

```python
from evidently.metrics import OutListValueCount

label_definition = DataDefinition(categorical_columns=["category"])
label_report = Report(
    [OutListValueCount(column="category", values=list(classifier.classes_), share_tests=[lte(0.01)])],
    include_tests=True,
)
new_label_share = {}
for quarter, labels in production_labels.groupby(production["quarter"]):
    snapshot = label_report.run(Dataset.from_pandas(labels.to_frame(), data_definition=label_definition))
    new_label_share[quarter] = snapshot.dict()["metrics"][0]["value"]["share"]
pd.Series(new_label_share).round(3)
```

```python
unknown = production_labels[~production_labels.isin(classifier.classes_)]
production.loc[unknown.index, "date"].groupby(unknown).agg(["min", "count"]).sort_values("min")
```

The editors introduced WORLD NEWS and U.S. NEWS, and brought back some categories from before 2015. Articles
about the same events now get different labels: this is concept drift. The model is not wrong in any absolute
sense, but it no longer does the job it is used for.

To detect such changes as soon as labels arrive, we treat the errors of the model as a stream of zeros and
ones, and watch its mean. [ADWIN](https://riverml.xyz/latest/api/drift/ADWIN/) (ADaptive WINdowing) keeps a
window of recent values and drops its older part whenever the two parts have significantly different means,
which signals a drift. [Page-Hinkley](https://riverml.xyz/latest/api/drift/PageHinkley/) accumulates deviations
from the running mean and signals a drift when the sum grows too large. Both are in
[River](https://riverml.xyz/), a library for online machine learning.

With a label delay, the error of an article is known only when later articles have already arrived. A detection
based on the error of article i happens at article i + delay.

```python
from river import base, drift

errors = (~production["correct"]).astype(int).to_numpy()


def detections(detector: base.DriftDetector, errors: np.ndarray, delay: int = 0) -> list[int]:
    found = []
    for i, error in enumerate(errors):
        detector.update(error)
        if detector.drift_detected:
            # the error of article i is known only when article i + delay arrives
            found.append(min(i + delay, len(errors) - 1))
    return found


found = detections(drift.ADWIN(), errors)
print(f"ADWIN: {len(found)} detections, first ones:", production["date"].iloc[found[:5]].dt.date.tolist())
```

#### Exercise 6 (3 points)

Measure how fast the error stream reveals the concept drift.

1. Run ADWIN for label delays of 0 and 5000 articles, and report the dates of the detections.
2. Plot the rolling accuracy over 500 articles, with vertical lines at the ADWIN detections (delay 0) and at
   the first appearance of WORLD NEWS and U.S. NEWS.
3. How many days after each new category does ADWIN fire? With a delay of 5000 articles, which signals from the
   previous sections would have warned you earlier?

```python
```

// comment here

---

## Anytime-valid alarms (optional)

Monitoring checks for drift again and again, after every batch. A test at the 0.05 level, repeated 100 times on
data without any drift, raises about 5 alarms. A **test martingale** avoids this. It is a "bet" against the data
staying the same: we start with 1 unit of money, and for every new example we bet on its p-value being unusual.
If the data does not change, p-values are uniform and we lose as often as we win. If it changes, the money
grows. By Ville's inequality, the probability that the money ever reaches 1/α without any change is at most α,
no matter how often we look. So the alarm is valid at any time, and there is no penalty for checking after
every example.

The p-values come from [conformal prediction](https://mapie.readthedocs.io/en/stable/): for each new example,
we compute a nonconformity score, e.g. the distance to its nearest neighbors in a calibration set, and the
p-value is the share of earlier scores that are at least as large. This needs no labels.
[MAPIE](https://mapie.readthedocs.io/en/stable/content/exchangeability-testing/) implements the p-values and
the martingales in `OnlineMartingaleTest`.

#### Exercise 7 (optional)

Compare a test martingale with repeated KS tests on the stream of 2019 and 2020 articles.

1. Shuffle the 2019 articles: the first 1000 are the calibration set, and the remaining 2019 articles are a
   stream without drift by construction. After them, the stream continues with all 2020 articles in time order.
   The nonconformity score of an article is the mean distance of its embedding to the 10 nearest neighbors in
   the calibration set. Tip: `NearestNeighbors(n_neighbors=10)`; for the calibration articles themselves, skip
   the first neighbor, which is the article itself.
2. Create `OnlineMartingaleTest(test_level=0.01, warn=False)`. For each stream score, compute the p-value with
   `compute_p_value()` against the calibration scores and all earlier stream scores, then update the
   martingale with `update_simple_jumper_martingale()`. When does it cross `reject_threshold`?
3. Run a KS test between the calibration scores and each window of 50 stream scores. How many windows from the
   shuffled 2019 part raise an alarm at 0.05, and when does the first 2020 window raise one? Plot the logarithm
   of the martingale against the position in the stream, with the KS alarms and the start of 2020. What do we
   pay for the guarantee of the martingale?

Bonus exercise, no points for it, do this if you want to.

```python
```

// comment here

---

## Where to go next

- Monitoring LLM and SLM applications: besides inputs and outputs, we track tokens, latency, cost, refusals,
  personal data and the quality of answers. Requests are recorded as traces, following the
  [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/), e.g. with
  [MLflow Tracing](https://mlflow.org/docs/latest/genai/tracing/).
- LLM judges: a language model grading outputs, e.g. with
  [Evidently LLM evaluators](https://docs.evidentlyai.com/metrics/customize_llm_judge). Small judges are
  biased and lenient, so measure their agreement with human labels before trusting them.
- Small safety classifiers, e.g. [Qwen3Guard](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B) or
  [Granite Guardian](https://huggingface.co/ibm-granite/granite-guardian-hap-38m), can serve as monitors for
  harmful inputs and outputs. Guardrails that block them are the topic of the LLMOps lab.
- Online learning and drift detection in streams: [River](https://riverml.xyz/).

## Lab assessment

Fill the code exercises in the Jupyter notebook, and send it with completed exercises and written comments in
Markdown cells.
