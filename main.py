# resume_scoring.py
import re
import pdfplumber
import pytesseract
from PIL import Image
import io
import os
import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel, pipeline
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- CONFIG ----------
NER_MODEL = "xlm-roberta-large-finetuned-conll03-english"
MODEL_PATH = "./distilbert-resume-mlm"
USE_SBERT_HYBRID = False
SBERT_MODEL = "all-mpnet-base-v2"

def load_job_description(path="job_description.txt"):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    with open(path, "w", encoding="utf-8") as f:
        f.write("")
    return ""

# ---------- WEIGHTS ----------
WEIGHTS = {
    "semantic": 0.50,
    "skill": 0.35,
    "experience": 0.15
}

SECTION_WEIGHTS = {
    "skills": 0.5,
    "education": 0.1,
    "cert": 0.1,
    "experience": 0.1,
    "fulltext": 0.2
}

# ---------- TEXT EXTRACTION ----------
def extract_text_from_pdf(path, use_ocr_if_empty=True):
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    if (not text.strip()) and use_ocr_if_empty:
        text = ocr_pdf(path)
    return text

def ocr_pdf(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for p in pdf.pages:
            pil = p.to_image(resolution=300).original
            page_text = pytesseract.image_to_string(pil)
            text += page_text + "\n"
    return text

def contains_word(text, word):
    pattern = r"\b" + re.escape(word.lower()) + r"\b"
    return re.search(pattern, text.lower()) is not None

# ---------- LOAD MODELS ----------
print("Loading NER model...")
ner_pipe = pipeline("ner", model=NER_MODEL, aggregation_strategy="simple",
                    device=0 if torch.cuda.is_available() else -1)

print("Loading your pretrained embedding model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
embed_model = AutoModel.from_pretrained(MODEL_PATH)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
embed_model.to(device)
embed_model.eval()

# SBERT
sbert = None
if USE_SBERT_HYBRID:
    print("Loading SBERT model...")
    sbert = SentenceTransformer(SBERT_MODEL)

# ---------- EMBEDDING HELPERS ----------
def mean_pooling(model_out, attention_mask):
    token_embeddings = model_out.last_hidden_state
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * mask, 1)
    sum_mask = mask.sum(1).clamp(min=1e-9)
    return sum_embeddings / sum_mask

def get_domain_embedding(text, max_length=512):
    encoded = tokenizer(text, truncation=True, padding=True,
                        max_length=max_length, return_tensors="pt").to(device)
    with torch.no_grad():
        out = embed_model(**encoded)
    pooled = mean_pooling(out, encoded["attention_mask"])[0].cpu().numpy()
    norm = np.linalg.norm(pooled)
    return pooled / norm if norm > 0 else pooled

def get_sbert_embedding(text):
    if sbert is None:
        return None
    emb = sbert.encode(text, convert_to_numpy=True)
    norm = np.linalg.norm(emb)
    return emb / norm if norm > 0 else emb

def build_weighted_embedding(info_dict, full_text,
                             section_weights=SECTION_WEIGHTS):
    vecs, ws = [], []

    if info_dict.get("skills"):
        vecs.append(get_domain_embedding("Skills: " + ", ".join(info_dict["skills"])))
        ws.append(section_weights["skills"])

    if info_dict.get("education"):
        vecs.append(get_domain_embedding("Education: " + ", ".join(info_dict["education"])))
        ws.append(section_weights["education"])

    if info_dict.get("certifications"):
        vecs.append(get_domain_embedding("Certifications: " + ", ".join(info_dict["certifications"])))
        ws.append(section_weights["cert"])

    if info_dict.get("experience_years"):
        vecs.append(get_domain_embedding("Experience years: " +
                       ", ".join([str(x) for x in info_dict["experience_years"]])))
        ws.append(section_weights["experience"])

    if full_text:
        vecs.append(get_domain_embedding(full_text[:4000]))
        ws.append(section_weights["fulltext"])

    vecs = np.vstack(vecs)
    ws = np.array(ws).reshape(-1, 1)
    weighted = (vecs * ws).sum(axis=0) / (ws.sum() + 1e-9)

    norm = np.linalg.norm(weighted)
    weighted = weighted / norm if norm > 0 else weighted

    if sbert:
        s_emb = get_sbert_embedding(full_text[:2000])
        if s_emb is not None:
            weighted = (weighted + s_emb) / 2
            weighted /= (np.linalg.norm(weighted) + 1e-9)

    return weighted

# ---------- CLEAN SKILL EXTRACTION ----------
VALID_SKILLS = [
    "python","machine learning","deep learning","pytorch","tensorflow",
    "sql","opencv","nlp","computer vision","docker","aws","azure","react",
    "pandas","numpy","keras","fastapi","power bi","matplotlib",
    "scikit-learn","flask","django"
]
# ---------- EDUCATION KEYWORDS ----------
EDU_KEYWORDS = [
    "bachelor",
    "bs",
    "b.s",
    "bs computer science",
    "bscs",
    "masters",
    "ms",
    "m.s",
    "ms computer science",
    "msc",
    "b.tech",
    "m.tech",
    "phd",
    "doctorate",
    "graduate",
    "undergraduate"
]

STOPWORDS = set([
    "muhammad","hasnain","shaikh","pakistan","nawabshah","address",
    "email","phone","karachi","vision","learning","table"
])
# ---------- IMPROVED CERTIFICATION DETECTION ----------
CERT_KEYWORDS = [
    "aws certified",
    "google certification",
    "microsoft certified",
    "azure certification",
    "professional certificate",
    "developer certificate",
    "certified engineer",
    "certificate"
]

# More accurate regex certification detection
CERT_REGEX = [
    r"aws certified [a-zA-Z ]+",
    r"google[a-zA-Z ]+certificate",
    r"microsoft[a-zA-Z ]+certificate",
    r"tensorflow developer certificate",
    r"deep learning certificate",
    r"machine learning certificate",
    r"[a-zA-Z ]+professional certificate"
]

def extract_certifications(text):
    text_lower = text.lower()
    certs = []

    # keyword detection
    for c in CERT_KEYWORDS:
        if c in text_lower:
            certs.append(c.title())

    # regex detection
    for pattern in CERT_REGEX:
        matches = re.findall(pattern, text_lower)
        for m in matches:
            certs.append(m.title())

    # remove duplicates
    certs = list(dict.fromkeys(certs))
    return certs


def is_valid_skill(word):
    w = word.lower().strip()

    if len(w) < 3:
        return False
    if w in STOPWORDS:
        return False
    if not any(c.isalpha() for c in w):
        return False
    if w.isdigit():
        return False

    for skill in VALID_SKILLS:
        if skill in w:
            return True
    return False

def extract_basic_info(resume_text):
    ner_entities = ner_pipe(resume_text[:4000])
    skills = []

    for ent in ner_entities:
        label = ent.get("entity_group", "")
        word = ent.get("word", "").strip()

        if label in ["PER", "LOC"]:
            continue

        if is_valid_skill(word):
            skills.append(word.lower())

    # rule-based detection
    for sk in VALID_SKILLS:
        if contains_word(resume_text, sk):
            skills.append(sk)

    skills = sorted(list(set(skills)))

    # Education
    education = [e for e in EDU_KEYWORDS if contains_word(resume_text, e)]

    # Certs
    certs = extract_certifications(resume_text)

    # Experience years
    exp_matches = re.findall(r"(\d+\.?\d*)\s*(?:years|year|yrs|yr)", resume_text.lower())
    experience_years = [float(x) for x in exp_matches] if exp_matches else []

    return {
        "skills": skills,
        "education": education,
        "certifications": certs,
        "experience_years": experience_years
    }

# ---------- SCORING ----------
def skill_match_score(resume_skills, required_skills):
    if not required_skills:
        return 1.0
    rs = [r.lower() for r in resume_skills]
    req = [r.lower() for r in required_skills]
    matched = sum(1 for skill in req for r in rs if skill == r or skill in r or r in skill)
    return matched / len(req)

def experience_score(experience_list, min_required):
    if not experience_list:
        return 1.0
    max_exp = max(experience_list)
    return 1.0 if max_exp >= min_required else max_exp / min_required

def semantic_similarity(vec1, vec2):
    sim = float(np.dot(vec1, vec2))
    return (sim + 1) / 2

def matching_degree(sem, skill_s, exp_s):
    final = (WEIGHTS["semantic"] * sem +
             WEIGHTS["skill"] * skill_s +
             WEIGHTS["experience"] * exp_s)
    return round(final * 100, 2)

# ---------- MAIN ----------
def evaluate_resume(resume_pdf_path, criteria_json_path):
    criteria = json.load(open(criteria_json_path, "r"))

    required_skills = criteria["required_skills"]
    preferred_skills = criteria["preferred_skills"]
    min_exp = criteria["min_experience_years"]
    required_certs = criteria["extra_requirements"]["certifications"]
    required_education = criteria["education_required"]

    resume_text = extract_text_from_pdf(resume_pdf_path)
    info = extract_basic_info(resume_text)

    resume_vec = build_weighted_embedding(info, resume_text)
    job_text = criteria["job_title"] + " " + " ".join(required_skills + preferred_skills)

    job_info = {
        "skills": required_skills + preferred_skills,
        "education": required_education,
        "certifications": required_certs,
        "experience_years": []
    }

    job_vec = build_weighted_embedding(job_info, job_text)

    sem = semantic_similarity(resume_vec, job_vec)
    skill_s = skill_match_score(info["skills"], required_skills + preferred_skills)
    exp_s = experience_score(info["experience_years"], min_exp)
    final_pct = matching_degree(sem, skill_s, exp_s)

    return {
        "match_score": final_pct,
        "semantic_similarity": round(sem, 3),
        "skill_score": round(skill_s, 3),
        "experience_score": round(exp_s, 3),
        "extracted_info": info
    }

if __name__ == "__main__":
    pdf_path=r"Test/resume1.pdf"
    output = evaluate_resume(pdf_path, "criteria.json")
    print(output)
