import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

# --- Pasul 1: Descarcă și încarcă lista de stop words ---
# (Rulează o singură dată)
nltk.download('stopwords') 
stop_words = set(stopwords.words('english')) # Folosim limba engleză

# --- Pasul 2: Încarcă setul de date ---
# Asigură-te că ai calea corectă către fișierul tău CSV
try:
    df = pd.read_csv('Resume.csv') 
except FileNotFoundError:
    print("Eroare: Fișierul CSV nu a fost găsit. Verifică numele și locația.")
    exit()

# --- Pasul 3: Curățarea DataFrame-ului ---
# Ne interesează doar 'Resume_str' și 'Category'
df = df[['Resume_str', 'Category']]

# Verificăm și eliminăm rândurile unde textul CV-ului sau categoria lipsesc
print(f"Dimensiune inițială: {df.shape[0]} CV-uri")
df = df.dropna()
print(f"Dimensiune după eliminarea valorilor nule: {df.shape[0]} CV-uri")

# Verificăm categoriile pe care le avem
print("\nCategorii disponibile:")
print(df['Category'].value_counts())

def curata_text(text):

    """
    Funcție pentru a curăța textul unui CV.
    1. Convertește la litere mici
    2. Elimină orice nu e literă (punctuație, numere, etc.)
    3. Tokenizează (împarte în cuvinte)
    4. Elimină stop words
    """
    # 1. Litere mici
    text = text.lower()
    
    # 2. Elimină orice nu e literă sau spațiu
    # re.sub(pattern, replacement, string)
    # [^a-z\s] înseamnă "orice caracter care NU este (^) o literă de la a-z SAU un spațiu (\s)"
    text = re.sub(r'[^a-z\s]', '', text)
    
    # 3. Tokenizează (împarte în cuvinte)
    cuvinte = text.split()
    
    # 4. Elimină stop words
    cuvinte_curatate = [cuv for cuv in cuvinte if cuv not in stop_words]
    
    # La final, returnăm lista de cuvinte curățate
    return cuvinte_curatate
# Să presupunem că codul de mai sus este în același script

print("\nÎncepe procesarea textului...")

# Aplicăm funcția pe fiecare rând din 'Resume_str'
# 'apply' trimite fiecare valoare din 'Resume_str' către funcția 'curata_text'
df['Tokens'] = df['Resume_str'].apply(curata_text)

print("Procesare finalizată.")

# --- Să vedem rezultatul ---
print("\nExemplu de CV original (primele 500 caractere):")
print(df['Resume_str'].iloc[0][:500])

print("\nAcelași CV după curățare (primele 30 cuvinte):")
print(df['Tokens'].iloc[0][:30])

# Acum avem un DataFrame gata pentru Faza 3
# Avem coloana 'Category' (Eticheta noastră, Y)
# Avem coloana 'Tokens' (Datele noastre de intrare, X)

# Salvează datele procesate pentru a nu repeta pasul ăsta (opțional, dar recomandat)
df.to_pickle('cv_uri_procesate.pkl')