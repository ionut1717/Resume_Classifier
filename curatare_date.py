import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
from nltk.util import ngrams
from collections import Counter
import sys

PROCENT_MAX_DOC_FREQ = 0.70
USE_BIGRAMS = True 

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)

DOMAIN_STOPWORDS = {
    'resume', 'cv', 'curriculum', 'vitae', 'name', 'phone', 'email', 
    'address', 'city', 'state', 'experience', 'education', 'skill', 
    'work', 'company', 'project', 'date', 'present', 'description'
}
base_stopwords = set(stopwords.words('english'))
ALL_STOPWORDS = base_stopwords.union(DOMAIN_STOPWORDS)

lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('J'): return wordnet.ADJ
    elif treebank_tag.startswith('V'): return wordnet.VERB
    elif treebank_tag.startswith('N'): return wordnet.NOUN
    elif treebank_tag.startswith('R'): return wordnet.ADV
    else: return wordnet.NOUN

def preprocesare_text(text):
    text = text.lower()
    text = re.sub(r'\.(?![a-z0-9])', ' ', text) 
    text = re.sub(r'[^a-z0-9\+\#\s]', ' ', text)
    
    tokens = text.split()

    pos_tags = nltk.pos_tag(tokens)
    
    tokens_lematizati = []
    for cuvant, tag in pos_tags:
        lemma = lemmatizer.lemmatize(cuvant, get_wordnet_pos(tag))
        
        if len(lemma) > 1 and lemma not in ALL_STOPWORDS:
            tokens_lematizati.append(lemma)
            
    tokens_finali = tokens_lematizati
    if USE_BIGRAMS and len(tokens_lematizati) > 1:
        bi_grame = list(ngrams(tokens_lematizati, 2))
        bi_grame_str = ['_'.join(bg) for bg in bi_grame]
        tokens_finali = tokens_lematizati + bi_grame_str
        
    return tokens_finali

def main():
    
    try:
        df = pd.read_csv('Resume.csv')
    except FileNotFoundError:
        print("EROARE FATALĂ: 'Resume.csv' lipsește.")
        sys.exit(1)

    df = df[['Resume_str', 'Category']].dropna()
    df['Tokens'] = df['Resume_str'].apply(preprocesare_text)
    
    doc_counts = Counter()
    for tokens in df['Tokens']:
        doc_counts.update(set(tokens))

    total_docs = len(df)
    prag_count = total_docs * PROCENT_MAX_DOC_FREQ
    
    cuvinte_prea_comune = {word for word, count in doc_counts.items() if count > prag_count}
    df['Tokens'] = df['Tokens'].apply(lambda tokens: [t for t in tokens if t not in cuvinte_prea_comune])
    
    output_file = 'cv_uri_procesate.pkl'
    df.to_pickle(output_file)

if __name__ == "__main__":
    main()