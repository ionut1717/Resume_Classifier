import pickle
from math import log
from collections import defaultdict

# --- Pasul 5.1: Încărcarea Modelului și a Setului de Test ---
print("--- Faza 5: Evaluarea Modelului ---")
print("Se încarcă modelul 'model_naive_bayes.pkl'...")

try:
    with open('model_naive_bayes.pkl', 'rb') as f:
        model_data = pickle.load(f)
    print("Model încărcat cu succes.")
    
    with open('set_test.pkl', 'rb') as f:
        # Încărcăm tuplul (X_test, y_test)
        X_test, y_test = pickle.load(f)
    print(f"Set de test încărcat cu succes: {len(X_test)} CV-uri.")
    
except FileNotFoundError as e:
    print(f"\nEROARE: Fișierul '{e.filename}' nu a fost găsit.")
    print("Asigură-te că ai rulat mai întâi scriptul 'antrenare.py'!")
    exit()

# Extragem componentele modelului
log_prioare = model_data['log_prioare']
log_conditionale = model_data['log_conditionale']
vocabular = model_data['vocabular']
categorii = model_data['categorii']

# --- Pasul 5.2: Funcție de Predicție (Top 1) ---
def prezice_top_1(tokens_cv, log_prioare, log_conditionale, vocabular, categorii):
    scoruri = {}
    
    for categorie in categorii:
        scor = log_prioare[categorie]
        
        for cuvant in tokens_cv:
            if cuvant in vocabular:
                # Folosim .get() pentru a accesa dict-ul normal
                # Punem 0 ca default, deși nu ar trebui să fie cazul
                scor += log_conditionale[categorie].get(cuvant, 0)
        
        scoruri[categorie] = scor
        
    predictie = max(scoruri.items(), key=lambda item: item[1])
    return predictie[0] 

# --- Pasul 5.3: Evaluarea ---
print("Începe evaluarea pe setul de test...")

predictii_corecte = 0
total_predictii = len(X_test)
matrice_confuzie = defaultdict(lambda: defaultdict(int))

# Iterăm prin setul de test (CV-uri și etichetele lor reale)
for tokens_cv, categorie_reala in zip(X_test, y_test):
    
    predictie = prezice_top_1(tokens_cv, log_prioare, log_conditionale, vocabular, categorii)
    
    matrice_confuzie[categorie_reala][predictie] += 1
    
    if predictie == categorie_reala:
        predictii_corecte += 1

# --- Pasul 5.4: Afișarea Rezultatelor ---
acuratete = (predictii_corecte / total_predictii) * 100

print("\n--- REZULTATE EVALUARE ---")
print(f"Total CV-uri testate: {total_predictii}")
print(f"Predicții corecte:   {predictii_corecte}")
print(f"Acuratețea modelului: {acuratete:.2f}%")

print("\n--- Exemplu Matrice de Confuzie (Unde a greșit modelul?) ---")
print("Cazuri 'INFORMATION-TECHNOLOGY' (Real):")
for predictie, count in matrice_confuzie['INFORMATION-TECHNOLOGY'].items():
    print(f"  - Prezise ca '{predictie}': {count} ori")

print("\nCazuri 'SALES' (Real):")
for predictie, count in matrice_confuzie['SALES'].items():
    print(f"  - Prezise ca '{predictie}': {count} ori")

print("\nCazuri 'HR' (Real):")
for predictie, count in matrice_confuzie['HR'].items():
    print(f"  - Prezise ca '{predictie}': {count} ori")