import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import sys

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
        pass

def main():
    try:
        model = joblib.load(MODEL_FILE)
        X_test, y_test = joblib.load(TEST_DATA_FILE)
        
    except FileNotFoundError:
        print("❌ EROARE: Nu găsesc fișierele. Asigură-te că ești în folderul corect.")
        sys.exit(1)
    except AttributeError as e:
        print(f"❌ EROARE CRITICĂ: {e}")
        print("Soluție: Asigură-te că definiția clasei MultinomialBayesCustom este în acest fișier.")
        sys.exit(1)

    if isinstance(model, dict):
        log_prioare = model['log_prioare']
        log_conditionale = model['log_conditionale']
        vocabular = model['vocabular']
        categorii = model['categorii']
    else:
        log_prioare = model.class_log_prior
        log_conditionale = model.feature_log_prob
        vocabular = model.vocab
        categorii = model.classes


    def predict_single(tokens):
        scores = {}
        for cat in categorii:
            current_score = log_prioare[cat]
            relevant_tokens = [t for t in tokens if t in vocabular]
            
            for token in relevant_tokens:
                if token in log_conditionale[cat]:
                    current_score += log_conditionale[cat][token]
            scores[cat] = current_score
        
        return max(scores, key=scores.get)


    try:
        y_pred = [predict_single(tokens) for tokens in X_test]
    except Exception as e:
        print(f"Eroare la predicție: {e}")
        sys.exit(1)


    print("RAPORT DE CLASIFICARE")
    print(classification_report(y_test, y_pred, zero_division=0))

    acc = accuracy_score(y_test, y_pred)
    print(f"ACURATEȚE GLOBALĂ: {acc*100:.2f}%")


    cm = confusion_matrix(y_test, y_pred, labels=categorii)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='viridis',
                xticklabels=categorii, yticklabels=categorii)
    plt.title(f'Matrice Confuzie (Acc: {acc*100:.1f}%)')
    plt.ylabel('Categorie Reală')
    plt.xlabel('Categorie Predisă')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    img_file = 'rezultat_matrice_confuzie.png'
    plt.savefig(img_file)
    print(f"✅ Grafic salvat ca '{img_file}'.")

if __name__ == "__main__":
    main()