"""Approach 1: training of the TF-IDF + logistic regression model (not deployed: the API only loads the result)."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline, make_union

from models import TfidfTagModel
from tagging import tune_threshold


def build_tfidf_pipeline(C: float = 4.0, char_ngrams: bool = True):
    # keeps c#, c++, .net, asp.net as single tokens
    words = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)[\w#+.]*\w[#+]*", sublinear_tf=True)
    features = make_union(words, TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True,
                                                 min_df=2)) if char_ngrams else words
    return make_pipeline(features, OneVsRestClassifier(LogisticRegression(C=C, max_iter=1000), n_jobs=-1))


def train_tfidf(X_train, Y_train, X_val, Y_val, tags, C: float = 4.0, char_ngrams: bool = True) -> TfidfTagModel:
    pipeline = build_tfidf_pipeline(C, char_ngrams).fit(X_train, Y_train)
    threshold = tune_threshold(Y_val, pipeline.predict_proba(X_val))
    features = "mots (1-2 grammes) + caractères (2-5 grammes)" if char_ngrams else "mots (1-2 grammes) seuls"
    return TfidfTagModel(pipeline, tags, threshold,
                         description=f"TF-IDF {features}, régression logistique (C={C:g}) par tag")
