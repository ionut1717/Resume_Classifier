import pandas as pd
import numpy as np
import joblib  # PIP INSTALL JOBLIB daca nu il ai
from collections import defaultdict
from sklearn.model_selection import train_test_split
import sys
import time


MIN_WORD_COUNT = 2
ALPHA_SMOOTHING = 0.5
INPUT_FILE = 'cv_uri_procesate.pkl'
MODEL_FILE = 'model_bayes_optimizat.pkl'
TEST_DATA_FILE = 'set_test.joblib'

class MultinomialBayesCustom:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_log_prior = {}    
        self.feature_log_prob = {}  
        self.classes = []
        self.vocab = set()
        self.vocab_size = 0

    def fit(self, X, y, min_count=1):
        count_total_docs = len(y)
        self.classes = np.unique(y)
        global_word_counts = defaultdict(int)
        
        for tokens in X:
            for token in tokens:
                global_word_counts[token] += 1
        
        initial_vocab_len = len(global_word_counts)
        self.vocab = {word for word, count in global_word_counts.items() if count >= min_count}
        self.vocab_size = len(self.vocab)
    
        class_word_counts = defaultdict(lambda: defaultdict(int))
        total_words_in_class = defaultdict(int)
        class_doc_counts = defaultdict(int)

        for tokens, category in zip(X, y):
            class_doc_counts[category] += 1
            for token in tokens:
                if token in self.vocab: 
                    class_word_counts[category][token] += 1
                    total_words_in_class[category] += 1

        for c in self.classes:
            self.class_log_prior[c] = np.log(class_doc_counts[c] / count_total_docs)
            
            self.feature_log_prob[c] = {}
            denominator = total_words_in_class[c] + (self.alpha * self.vocab_size)
            log_denominator = np.log(denominator)
            
            current_counts = class_word_counts[c]
            for word in self.vocab:
                count = current_counts.get(word, 0)
                self.feature_log_prob[c][word] = np.log(count + self.alpha) - log_denominator

def main():

    try:
        df = pd.read_pickle(INPUT_FILE)
    except FileNotFoundError:
        print("EROARE: Nu găsesc fișierul de date. Rulează preprocesarea!")
        sys.exit(1)

    X = df['Tokens'].values
    y = df['Category'].values


    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )


    joblib.dump((X_test, y_test), TEST_DATA_FILE)

    model = MultinomialBayesCustom(alpha=ALPHA_SMOOTHING)
    
    # AICI ESTE CHEIA: min_count=5 elimină zgomotul care ți-a crăpat codul anterior
    model.fit(X_train, y_train, min_count=MIN_WORD_COUNT)

    joblib.dump(model, MODEL_FILE, compress=3)
if __name__ == "__main__":
    main()