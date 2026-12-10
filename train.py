"""
Sentiment Analysis (NLP)
------------------------
Builds a small labeled corpus of movie-review-style sentences (generated
locally from templates with varied wording — fully offline, no downloads)
and trains a TF-IDF + Logistic Regression pipeline to classify reviews
as positive or negative.

Outputs:
    - data/reviews.csv       (the generated corpus, saved for inspection)
    - results/metrics.json   (accuracy + per-class precision/recall/F1)

Run:
    python train.py
"""

import csv
import json
import random
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
DATA_DIR = BASE_DIR / "data"

# ---------------------------------------------------------------------------
# 1. Corpus generation (template-based, varied wording)
# ---------------------------------------------------------------------------
POSITIVE_TEMPLATES = [
    "An absolutely {adj} film with a {noun} that kept me hooked from start to finish.",
    "I loved every minute of this movie, the acting was {adj} and the story was {noun2}.",
    "A truly {adj} experience, brilliant performances and a {noun} full of heart.",
    "This movie is a masterpiece, {adj} direction and an unforgettable {noun}.",
    "Wonderful storytelling, the cast was {adj} and the ending left me smiling.",
    "One of the best films I have seen this year, simply {adj} in every way.",
    "The plot was {noun2} and the performances were nothing short of {adj}.",
    "A delightful movie with {adj} characters and a beautifully written {noun}.",
    "Highly recommended, an {adj} film that delivers on every promise.",
    "The cinematography was stunning and the story felt genuinely {noun2}.",
    "I walked out of the theater happy, this film is pure {noun2} entertainment and {adj} fun.",
    "Smart, funny and {adj}, this is how movies should be made.",
    "An instant classic, the {noun} is moving and the acting is {adj}.",
    "Great pacing, {adj} dialogue and a finale that truly pays off.",
    "This film exceeded all my expectations, it is {adj} from beginning to end.",
]

NEGATIVE_TEMPLATES = [
    "An absolutely {adj} film with a {noun} that dragged on forever.",
    "I was bored throughout this movie, the acting was {adj} and the story was {noun2}.",
    "A truly {adj} experience, wooden performances and a {noun} full of holes.",
    "This movie is a mess, {adj} direction and a forgettable {noun}.",
    "Weak storytelling, the cast was {adj} and the ending left me annoyed.",
    "One of the worst films I have seen this year, simply {adj} in every way.",
    "The plot was {noun2} and the performances were painfully {adj}.",
    "A tedious movie with {adj} characters and a badly written {noun}.",
    "Not recommended at all, an {adj} film that fails on every level.",
    "The cinematography was dull and the story felt completely {noun2}.",
    "I walked out of the theater frustrated, this film is pure {noun2} nonsense and {adj} filler.",
    "Predictable, slow and {adj}, this is how movies should never be made.",
    "A total disappointment, the {noun} is confusing and the acting is {adj}.",
    "Poor pacing, {adj} dialogue and a finale that falls completely flat.",
    "This film wasted a good idea, it is {adj} from beginning to end.",
]

POS_ADJ = [
    "fantastic", "brilliant", "superb", "excellent", "outstanding",
    "wonderful", "amazing", "great", "delightful", "impressive",
    "charming", "powerful", "engaging", "memorable", "refreshing",
]
POS_NOUN = ["storyline", "script", "plot", "screenplay", "narrative"]
POS_NOUN2 = ["moving", "heartwarming", "inspiring", "gripping", "touching", "uplifting"]

NEG_ADJ = [
    "terrible", "awful", "dreadful", "horrible", "weak",
    "boring", "dull", "lazy", "painful", "embarrassing",
    "clumsy", "lifeless", "annoying", "forgettable", "mediocre",
]
NEG_NOUN = ["storyline", "script", "plot", "screenplay", "narrative"]
NEG_NOUN2 = ["confusing", "hollow", "pointless", "predictable", "messy", "uninspired"]


def build_corpus(per_class: int = 90, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a balanced corpus of labeled short reviews from templates."""
    rng = random.Random(seed)
    rows = []

    for _ in range(per_class):
        text = rng.choice(POSITIVE_TEMPLATES).format(
            adj=rng.choice(POS_ADJ),
            noun=rng.choice(POS_NOUN),
            noun2=rng.choice(POS_NOUN2),
        )
        rows.append({"review": text, "sentiment": "positive"})

    for _ in range(per_class):
        text = rng.choice(NEGATIVE_TEMPLATES).format(
            adj=rng.choice(NEG_ADJ),
            noun=rng.choice(NEG_NOUN),
            noun2=rng.choice(NEG_NOUN2),
        )
        rows.append({"review": text, "sentiment": "negative"})

    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 2. Train & evaluate
# ---------------------------------------------------------------------------
def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = build_corpus()
    corpus_path = DATA_DIR / "reviews.csv"
    df.to_csv(corpus_path, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"Corpus: {len(df)} reviews "
          f"({(df['sentiment'] == 'positive').sum()} positive / "
          f"{(df['sentiment'] == 'negative').sum()} negative)")
    print(f"Saved corpus -> {corpus_path}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["review"], df["sentiment"],
        test_size=0.25, random_state=RANDOM_STATE, stratify=df["sentiment"],
    )

    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    print(f"\nTest accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    metrics = {
        "accuracy": round(float(acc), 4),
        "positive": {
            "precision": round(report["positive"]["precision"], 4),
            "recall": round(report["positive"]["recall"], 4),
            "f1": round(report["positive"]["f1-score"], 4),
        },
        "negative": {
            "precision": round(report["negative"]["precision"], 4),
            "recall": round(report["negative"]["recall"], 4),
            "f1": round(report["negative"]["f1-score"], 4),
        },
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }

    metrics_path = RESULTS_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
