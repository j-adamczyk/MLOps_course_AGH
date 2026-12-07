# Lab 8 - data & model monitoring

This lab concerns monitoring ML models after deployment: checking the quality of incoming data, detecting
drift in features and in text embeddings, explaining drift, and estimating and tracking model performance
when labels arrive late or not at all.

![The accuracy estimated from the model's confidence stays around 60% quarter after quarter, while the real accuracy drops to 13% in some quarters, and an alarm on the model's errors fires at the start of the first large drop](images/confidence_accuracy.svg)

**Learning plan**
1. What can be monitored and when:
   - inputs, predictions and performance
   - label delay
2. Data quality:
   - Evidently reports and tests for incoming batches
3. Data drift:
   - statistical tests vs distances, multiple testing
   - monitoring over time with Evidently dashboards
4. Text and embedding drift:
   - static embeddings, domain classifier
   - explaining drift and verifying the explanation
   - explaining drift with a small language model (optional)
5. Model performance:
   - estimating accuracy without labels (average confidence, CBPE)
   - label shift estimation (BBSE)
   - concept drift with delayed labels (ADWIN, Page-Hinkley)
   - anytime-valid alarms with conformal test martingales (optional)

**Necessary software**
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

Note that you should also activate `uv` project and install dependencies with `uv sync`.
Everything runs on CPU.

**Lab**

See [lab instruction](LAB_INSTRUCTION.ipynb), also available as [Markdown](LAB_INSTRUCTION.md).
Laboratory is worth 15 points.

**Homework**

There is no homework for this lab.

**Data**

In the lab, we will be using the [News Category Dataset](https://huggingface.co/datasets/heegyu/news-category-dataset)
by R. Misra (CC BY 4.0): about 210 thousand HuffPost headlines with categories, from 2012 to 2022.

**Models**

In the lab, we will be using the [potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) static
embedding model and, in the optional part, the [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) language model.

**Additional resources**
- [Evidently documentation](https://docs.evidentlyai.com/)
- [Data distribution shifts and monitoring](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html)
- ["Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift" S. Rabanser et al.](https://arxiv.org/abs/1810.11953)
- [River: drift detection](https://riverml.xyz/latest/api/overview/#drift)
