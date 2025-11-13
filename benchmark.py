import pandas as pd
import numpy as np
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import sys
import time
from tqdm import tqdm

#Cele mai bune configurari pe care eu le-am testat
NUMAR_RULARI = 100  
MIN_WORD_COUNT = 5
ALPHA_SMOOTHING = 1.0
INPUT_FILE = 'cv_uri_procesate.pkl'

class MultinomialBayesCustom:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_log_prior = {}
        self.feature_log_prob = {}
        self.classes = []
        self.vocab = set()

    def fit(self, X, y, min_count=1):
        count_total_docs = len(y)
        self.classes = np.unique(y)
        
        global_counts = defaultdict(int)
        for tokens in X:
            for t in tokens: global_counts[t] += 1
            
        self.vocab = {w for w, c in global_counts.items() if c >= min_count}
        self.vocab_size = len(self.vocab)
        
        class_counts = defaultdict(lambda: defaultdict(int))
        total_in_class = defaultdict(int)
        doc_counts = defaultdict(int)

        for tokens, cat in zip(X, y):
            doc_counts[cat] += 1
            relevant_tokens = [t for t in tokens if t in self.vocab]
            for t in relevant_tokens:
                class_counts[cat][t] += 1
                total_in_class[cat] += 1

        for c in self.classes:
            self.class_log_prior[c] = np.log(doc_counts[c] / count_total_docs)
            self.feature_log_prob[c] = {}
            
            denom = np.log(total_in_class[c] + (self.alpha * self.vocab_size))
            cur_counts = class_counts[c]
            
            for w in self.vocab:
                if w in cur_counts: 
                    self.feature_log_prob[c][w] = np.log(cur_counts[w] + self.alpha) - denom
            
            self.feature_log_prob[c]['__DEFAULT__'] = np.log(self.alpha) - denom

    def predict(self, X_test):
        y_pred = []
        for tokens in X_test:
            scores = {}
            relevant_tokens = [t for t in tokens if t in self.vocab]
            
            for cat in self.classes:
                score = self.class_log_prior[cat]
                default_val = self.feature_log_prob[cat]['__DEFAULT__']
                
                for token in relevant_tokens:
                    score += self.feature_log_prob[cat].get(token, default_val)
                
                scores[cat] = score
            y_pred.append(max(scores, key=scores.get))
        return y_pred

def main():
    
    try:
        df = pd.read_pickle(INPUT_FILE)
        X_all = df['Tokens'].values
        y_all = df['Category'].values
        print(f"Date încărcate: {len(X_all)} CV-uri.")
    except FileNotFoundError:
        print("Nu găsesc cv_uri_procesate.pkl")
        sys.exit(1)

    rezultate_accuracies = []

    start_total = time.time()
    
    for i in tqdm(range(NUMAR_RULARI), desc="Antrenare & Testare"):
        seed = i 
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=0.2, random_state=seed, stratify=y_all
        )
        
        model = MultinomialBayesCustom(alpha=ALPHA_SMOOTHING)
        model.fit(X_train, y_train, min_count=MIN_WORD_COUNT)
        
        predictii = model.predict(X_test)
        
        acc = accuracy_score(y_test, predictii)
        rezultate_accuracies.append(acc)

    total_time = time.time() - start_total

    acc_medie = np.mean(rezultate_accuracies) * 100
    acc_std = np.std(rezultate_accuracies) * 100
    acc_min = np.min(rezultate_accuracies) * 100
    acc_max = np.max(rezultate_accuracies) * 100

    print("REZULTATE FINALE (STRESS TEST)")
    print(f"Medie Acuratețe:     {acc_medie:.2f}%")
    print(f"Deviație Standard:   ±{acc_std:.2f}%")
    print(f"Cel mai prost seed:  {acc_min:.2f}%")
    print(f"Cel mai bun seed:    {acc_max:.2f}%")

    if acc_std < 2.0:
        print("Concluzie: Modelul este STABIL.")
    else:
        print("Concluzie: Modelul este INSTABIL (rezultatele variază prea mult).")

if __name__ == "__main__":
    main()