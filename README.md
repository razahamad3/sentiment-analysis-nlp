# Sentiment Analysis (NLP) 🎬

A natural language processing project that classifies movie-review-style sentences as **positive** or **negative** using a TF-IDF + Logistic Regression pipeline.

## Problem

Businesses receive far more text feedback (reviews, comments, surveys) than anyone can read manually. Sentiment analysis automates the first pass: sorting text into positive and negative so trends can be measured at scale.

## Approach

1. **Corpus generation** — a labeled corpus of short movie reviews is generated locally from sentence templates with varied wording (fully offline — no downloads, no external datasets). The corpus is saved to `data/reviews.csv` for inspection.
2. **Text representation** — `TfidfVectorizer` converts reviews into TF-IDF features using unigrams and bigrams.
3. **Modeling** — Logistic Regression is trained on the TF-IDF features inside a single scikit-learn `Pipeline`.
4. **Evaluation** — stratified 75/25 train/test split; accuracy and a full per-class classification report are produced.

## Dataset

A balanced, template-generated corpus of **180 short reviews** (90 positive, 90 negative). Reviews are built from 15 positive and 15 negative sentence templates filled with varied sentiment adjectives and nouns, e.g.:

- ✅ *"An absolutely fantastic film with a storyline that kept me hooked from start to finish."*
- ❌ *"The plot was confusing and the performances were painfully weak."*

Because the corpus is template-based, the task is deliberately easy — the value of the project is the clean, standard NLP pipeline, which works unchanged on real-world review data.

## Results

Results from running `train.py` (saved to `results/metrics.json`), on a held-out test set of 45 reviews:

| Metric | Score |
|---|---|
| **Accuracy** | **0.9778** |

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Positive | 0.9565 | 1.0000 | 0.9778 |
| Negative | 1.0000 | 0.9565 | 0.9778 |

The model made only **1 mistake out of 45** test reviews.

## How to Run

```bash
# 1. (Optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train and evaluate
python train.py
```

Outputs are written to `results/metrics.json`, and the generated corpus to `data/reviews.csv`.

## Project Structure

```
sentiment-analysis-nlp/
├── train.py              # Corpus generation, training, evaluation
├── requirements.txt
├── data/
│   └── reviews.csv       # Generated labeled corpus (180 reviews)
├── results/
│   └── metrics.json      # Accuracy + per-class precision/recall/F1
├── LICENSE
└── README.md
```

## Future Improvements

- Train on a real dataset (e.g., IMDb reviews) and compare accuracy
- Add text cleaning steps (stop-word handling, stemming) and measure their impact
- Compare against Naive Bayes and a linear SVM
- Inspect the most influential words per class from the model coefficients
- Try a small neural network / transformer model (e.g., DistilBERT) for comparison

## License

MIT — see [LICENSE](LICENSE).
