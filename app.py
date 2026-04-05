import os
import re
import pdfplumber
import nltk
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import fuzz
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# ---------------- INIT ----------------
NLTK_DATA_PATH = "./nltk_data"
nltk.data.path.append(NLTK_DATA_PATH)

def setup_nltk():
    try:
        stopwords.words("english")
    except:
        nltk.download("punkt")
        nltk.download("wordnet")
        nltk.download("stopwords")

setup_nltk()

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---------------- TEXT CLEANING ----------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\+#\.]", " ", text)
    
    tokens = nltk.word_tokenize(text)

    tokens = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token not in stop_words and len(token) > 2
    ]

    return " ".join(tokens)

# ---------------- PDF EXTRACTION ----------------
def extract_pdf(path):
    try:
        with pdfplumber.open(path) as pdf:
            return " ".join(
                page.extract_text() or "" for page in pdf.pages
            )
    except Exception:
        return ""

# ---------------- FEATURE EXTRACTION ----------------
def extract_keywords(text):
    tokens = nltk.word_tokenize(text)
    keywords = set()

    # single words
    for word in tokens:
        if len(word) > 2:
            keywords.add(lemmatizer.lemmatize(word))

    # bigrams (phrases)
    for i in range(len(tokens) - 1):
        phrase = tokens[i] + " " + tokens[i + 1]
        if len(phrase) > 5:
            keywords.add(phrase)

    return keywords

# ---------------- MATCHING ENGINE ----------------
def match_keywords(jd_keywords, resume_keywords):
    matched = set()

    for jd in jd_keywords:
        if jd in resume_keywords:
            matched.add(jd)
            continue

        # fuzzy matching
        for rk in resume_keywords:
            if fuzz.partial_ratio(jd, rk) > 85:
                matched.add(jd)
                break

    return matched

# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/match", methods=["POST"])
def match():
    if "resume" not in request.files:
        return jsonify({"error": "Resume file missing"}), 400

    file = request.files["resume"]
    jd_text = request.form.get("job_description", "")

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    resume_text = extract_pdf(filepath)
    os.remove(filepath)

    if not resume_text.strip():
        return jsonify({"error": "Unreadable or empty PDF"}), 400

    # -------- PROCESS --------
    cleaned_resume = clean_text(resume_text)
    cleaned_jd = clean_text(jd_text)

    jd_keywords = extract_keywords(cleaned_jd)
    resume_keywords = extract_keywords(cleaned_resume)

    matched = match_keywords(jd_keywords, resume_keywords)

    # -------- SCORING --------
    keyword_score = (
        (len(matched) / len(jd_keywords)) * 100 if jd_keywords else 0
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([cleaned_resume, cleaned_jd])

    semantic_score = cosine_similarity(
        tfidf_matrix[0:1], tfidf_matrix[1:2]
    )[0][0] * 100

    final_score = (0.7 * keyword_score) + (0.3 * semantic_score)

    missing = jd_keywords - matched

    # -------- RESPONSE --------
    return jsonify({
        "score": round(min(final_score, 100), 2),
        "keyword_score": round(keyword_score, 2),
        "semantic_score": round(semantic_score, 2),
        "matched": sorted(list(matched))[:15],
        "missing": sorted(list(missing))[:15],
        "message": (
            "Strong Fit" if final_score > 75 else
            "Moderate Fit" if final_score > 40 else
            "Weak Fit"
        )
    })

# ---------------- RUN ----------------
if __name__ == "__main__":
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(debug=True)