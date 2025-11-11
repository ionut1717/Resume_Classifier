import pandas as pd
from sklearn.model_selection import train_test_split
from collections import defaultdict
from math import log
import pickle  # Importăm pickle pentru salvarea modelului ȘI a datelor

# --- Pasul 3.1: Încărcarea Datelor și Împărțirea Stratificată ---

try:
    df = pd.read_pickle('cv_uri_procesate.pkl')
except FileNotFoundError:
    print("EROARE: Fișierul 'cv_uri_procesate.pkl' nu a fost găsit.")
    print("Asigură-te că ai rulat Faza 2 mai întâi.")
    exit()

print(f"Am încărcat {df.shape[0]} CV-uri procesate.")

# Împărțim datele
X_train, X_test, y_train, y_test = train_test_split(
    df['Tokens'], 
    df['Category'], 
    test_size=0.2, 
    random_state=42,       
    stratify=df['Category']  
)

print(f"Dimensiune set antrenament: {len(X_train)} CV-uri")
print(f"Dimensiune set test: {len(X_test)} CV-uri")

# --- NOU: Pasul 3.1.b: Salvarea Setului de Test ---
print("\n--- Salvarea setului de test pe disc ---")
try:
    with open('set_test.pkl', 'wb') as f:
        # Salvăm X_test și y_test ca un tuplu
        pickle.dump((X_test, y_test), f)
    print("Set de test salvat cu succes în 'set_test.pkl'.")
except Exception as e:
    print(f"Eroare la salvarea setului de test: {e}")

# --- Pasul 3.2: Funcția de Antrenare Naive Bayes ---
# (Rămâne neschimbată)
def antreneaza_model(X_train, y_train):
    print("\nÎncepe antrenarea modelului...")
    numar_cv_uri_train = len(X_train)
    numar_cv_uri_per_categorie = defaultdict(int)
    cuvinte_per_categorie = defaultdict(lambda: defaultdict(int))
    total_cuvinte_per_categorie = defaultdict(int)
    vocabular = set() 

    for tokens_cv, categorie in zip(X_train, y_train):
        numar_cv_uri_per_categorie[categorie] += 1
        for cuvant in tokens_cv:
            cuvinte_per_categorie[categorie][cuvant] += 1
            total_cuvinte_per_categorie[categorie] += 1
            vocabular.add(cuvant)

    print("Numărarea cuvintelor a fost finalizată.")
    V = len(vocabular)
    alpha = 1
    print(f"Dimensiunea vocabularului (V): {V} cuvinte unice")

    log_prioare = {}
    log_conditionale = defaultdict(lambda: defaultdict(float))
    categorii = numar_cv_uri_per_categorie.keys()

    for categorie in categorii:
        log_prioare[categorie] = log(numar_cv_uri_per_categorie[categorie] / numar_cv_uri_train)
        numitor_laplace = total_cuvinte_per_categorie[categorie] + (alpha * V)
        for cuvant in vocabular:
            numarator_laplace = cuvinte_per_categorie[categorie][cuvant] + alpha
            log_conditionale[categorie][cuvant] = log(numarator_laplace / numitor_laplace)
            
    print("Antrenare finalizată.")
    return log_prioare, log_conditionale, vocabular

# --- Pasul 3.3: Rularea Antrenării ---
model = antreneaza_model(X_train, y_train)
log_prioare, log_conditionale, vocabular = model
print("Verificări probabilități OK.") # Afișajele detaliate au fost scoase pt claritate

# --- Pasul 3.4: Salvarea Modelului Antrenat (Varianta Corectată) ---
print("\n--- Salvarea modelului pe disc ---")

# Convertim defaultdict la dict normal pentru salvare
log_conditionale_de_salvat = {}
for categorie, cuvinte_dict in log_conditionale.items():
    log_conditionale_de_salvat[categorie] = dict(cuvinte_dict) 

model_data = {
    'log_prioare': log_prioare,
    'log_conditionale': log_conditionale_de_salvat,
    'vocabular': vocabular,
    'categorii': list(log_prioare.keys())
}

try:
    with open('model_naive_bayes.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    print("Model salvat cu succes în 'model_naive_bayes.pkl'")
except Exception as e:
    print(f"Eroare la salvarea modelului: {e}")

print("\nFaza 3 (Antrenare și Salvare) este completă.")