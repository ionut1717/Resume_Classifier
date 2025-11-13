# 📄 Multinomial Naive Bayes Resume Classifier

## 📌 Descriere Generală
Acest proiect implementează de la zero un **Clasificator Bayes Multinomial** pentru categorisirea automată a CV-urilor în 24 de domenii profesionale (ex: IT, HR, Banking, Aviation).

Spre deosebire de utilizarea bibliotecilor standard (precum `sklearn.naive_bayes`), acest proiect construiește logica matematică (calculul probabilităților a priori și condiționate) manual, abordând provocări specifice NLP:
* **Dezechilibrul claselor** (Class Imbalance).
* **Zgomotul semantic** din textele brute (OCR artifacts).
* **Varianța mare** a vocabularului tehnic.

## 🚀 Funcționalități & Optimizări Tehnice

### 1. Pipeline ETL Avansat
Nu am folosit doar "bag-of-words" simplu. Preprocesarea include:
* **Regex Custom:** Eliminarea punctuației păstrând termenii tehnici (ex: `.NET`, `C++`, `Node.js`).
* **Lematizare Contextuală:** Folosirea POS-tagging (Part of Speech) pentru a lematiza corect verbele vs. substantivele.
* **Feature Engineering (N-grame):** Generarea de bigrame (ex: `machine_learning`, `project_manager`) pentru a captura contextul local, crescând puterea de discriminare a modelului.

### 2. Optimizare: Frequency Pruning (`min_count=5`)
Vocabularul brut conținea peste **550.000 tokeni**, majoritatea fiind zgomot (greșeli de scriere, coduri unice).
* **Soluție:** Am implementat un filtru de frecvență care elimină cuvintele cu mai puțin de 5 apariții.
* **Rezultat:** Reducerea dimensiunii modelului cu **~90%**, prevenirea *overfitting-ului* pe cuvinte rare și îmbunătățirea vitezei de inferență.

### 3. Validare Robustă (Monte Carlo Stress-Test)
Pentru a demonstra că rezultatele nu sunt rodul unei partiționări norocoase, am rulat un benchmark pe **100 de seed-uri aleatoare**.
* **Rezultat:** Modelul este extrem de stabil, cu o deviație standard de doar **±1.64%**.

## 📊 Performanță și Metrici

Modelul stabilește un baseline solid pentru clasificarea textului brut, depășind semnificativ clasificarea aleatorie (care ar avea o acuratețe de ~4%).

| Metrică | Valoare Obținută |
| :--- | :--- |
| **Acuratețe Medie (100 rulări)** | **56.78%** |
| **Stabilitate (Deviație Std)** | **±1.64%** |
| **Best Case Seed** | 60.76% |
| **Worst Case Seed** | 51.91% |

### Analiza pe Categorii (F1-Score)
* **Performanță Înaltă:** `IT` (Recall 1.00), `HR`, `Banking` – vocabular specific și distinct.
* **Provocări:** `Sales` vs `Business-Development` – suprapunere semantică masivă (cuvinte comune: *client, target, revenue*).
* **Limitări:** `Automobile`, `BPO` – eșec cauzat de lipsa datelor de antrenament (sub 10 exemple).

![Matrice de Confuzie](rezultat_matrice_confuzie.png)
*(Vizualizarea erorilor de confuzie între clase)*

## 🧠 Modelul Matematic

Algoritmul se bazează pe Teorema lui Bayes, calculată în spațiul logaritmic pentru stabilitate numerică (evitarea *floating point underflow*).

**1. Funcția de Decizie (MAP - Maximum A Posteriori):**
$$\hat{y} = \underset{c \in C}{\text{argmax}} \left( \log P(c) + \sum_{i=1}^{n} \log P(w_i | c) \right)$$

**2. Estimarea Probabilităților (Antrenare):**
Folosim **Laplace Smoothing** ($\alpha=1$) pentru a gestiona cuvintele care nu apar în setul de antrenament:

$$\log P(w|c) = \log \left( \frac{\text{count}(w, c) + \alpha}{\text{count}(c) + \alpha \cdot |V|} \right)$$

Unde $|V|$ este dimensiunea vocabularului unic după pruning.

## 🛠️ Instalare și Utilizare

### 1. Cerințe
```bash
pip install pandas numpy nltk joblib scikit-learn seaborn matplotlib tqdm
```
### 2. Rulare Pipeline
Curățare date: Generează cv_uri_procesate.pkl.
```bash
python curatare_date.py
```
Antrenare Model: Generează model_bayes_optimizat.pkl și setul de test.
```bash
python antrenare.py
```
Evaluare Metrică: Afișează raportul detaliat și generează graficele.
```bash
python evaluare.py
```
(Opțional) Stress Test: Rulează benchmark-ul de 100 de iterații.
```bash
python benchmark.py
```
