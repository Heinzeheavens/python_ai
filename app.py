import base64
import io
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional

import fitz  # PyMuPDF
from fastapi import FastAPI, Header, HTTPException, Request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="TalentBridge AI Engine")

AI_SERVICE_TOKEN = os.getenv("AI_SERVICE_TOKEN", "")
CV_STORAGE = os.getenv("CV_STORAGE", r"C:\xampp\htdocs\seeker.com\storage\cvs")

TECHNICAL_SKILLS = [
    "Python", "PHP", "JavaScript", "TypeScript", "Java", "C#", "C++", "Go", "Ruby", "Swift", "Kotlin",
    "HTML", "CSS", "SQL", "MySQL", "PostgreSQL", "MongoDB", "Redis", "SQLite", "Oracle",
    "Laravel", "Symfony", "CodeIgniter", "React", "Vue", "Angular", "Next.js", "Node.js", "Express",
    "Django", "Flask", "FastAPI", "Spring Boot", ".NET", "Bootstrap", "Tailwind CSS",
    "Git", "Docker", "Kubernetes", "AWS", "Azure", "Google Cloud", "Linux", "REST API", "GraphQL",
    "Machine Learning", "Deep Learning", "Data Analysis", "Pandas", "NumPy", "Scikit-learn", "TensorFlow", "PyTorch",
    "Power BI", "Tableau", "Excel", "SPSS", "R", "MATLAB", "AutoCAD", "SolidWorks", "GIS",
    "Jira", "Figma", "UI/UX", "Cybersecurity", "Networking", "CCNA", "Windows Server", "Active Directory",
    "QuickBooks", "SAP", "Sage", "Tally", "Financial Modeling", "Auditing", "Taxation", "Bookkeeping",
    "SEO", "Google Analytics", "CRM", "Salesforce", "HubSpot", "ERP"
]

SOFT_SKILLS = [
    "Communication", "Leadership", "Teamwork", "Problem Solving", "Time Management",
    "Critical Thinking", "Project Management", "Agile", "Scrum", "Adaptability",
    "Negotiation", "Customer Service", "Conflict Resolution", "Public Speaking",
    "Attention to Detail", "Analytical Thinking", "Stakeholder Management", "Mentoring"
]

JOB_CATEGORIES: Dict[str, List[str]] = {
    "Software & Web Development": [
        "python", "php", "javascript", "typescript", "java", "c#", "c++", "laravel", "react", "vue",
        "angular", "node.js", "django", "flask", "fastapi", "html", "css", "git", "rest api", "software",
        "developer", "programmer", "full stack", "frontend", "backend", "mobile app"
    ],
    "Data Science, Analytics & AI": [
        "machine learning", "deep learning", "data analysis", "data science", "pandas", "numpy",
        "scikit-learn", "tensorflow", "pytorch", "power bi", "tableau", "sql", "spss", "statistics", "ai"
    ],
    "IT Infrastructure, Networking & Cybersecurity": [
        "networking", "cybersecurity", "linux", "aws", "azure", "google cloud", "docker", "kubernetes",
        "ccna", "firewall", "system administrator", "helpdesk", "it support", "active directory"
    ],
    "Finance, Accounting & Auditing": [
        "accounting", "accountant", "cpa", "auditing", "audit", "taxation", "tax", "quickbooks",
        "sap", "bookkeeping", "financial analysis", "financial modeling", "payroll", "budgeting", "ifrs"
    ],
    "Sales, Marketing & Digital Media": [
        "marketing", "digital marketing", "seo", "social media", "sales", "crm", "content writing",
        "branding", "advertising", "business development", "lead generation", "google analytics"
    ],
    "Engineering & Construction": [
        "civil engineering", "mechanical engineering", "electrical engineering", "autocad", "solidworks",
        "construction", "quantity surveying", "architect", "structural", "maintenance engineer"
    ],
    "Human Resources & Administration": [
        "human resources", "hr", "recruitment", "talent acquisition", "onboarding", "employee relations",
        "office administration", "administrative assistant", "receptionist", "secretarial"
    ],
    "Supply Chain, Procurement & Logistics": [
        "supply chain", "procurement", "logistics", "inventory", "warehouse", "purchasing",
        "fleet management", "import", "export", "customs", "distribution"
    ],
    "Healthcare & Medical": [
        "nursing", "nurse", "clinical", "medical", "pharmacy", "pharmacist", "public health",
        "laboratory", "patient care", "hospital", "doctor", "healthcare"
    ],
    "Education & Training": [
        "teacher", "teaching", "lecturer", "tutor", "curriculum", "education", "training", "instructor"
    ],
    "Customer Support & Operations": [
        "customer service", "customer support", "call center", "operations", "client relations", "service desk"
    ]
}

KENYA_AND_REGIONAL_CITIES = [
    "Nairobi", "Mombasa", "Kisumu", "Nakuru", "Eldoret", "Thika", "Kiambu", "Machakos", "Nyeri",
    "Meru", "Kakamega", "Kilifi", "Malindi", "Naivasha", "Kitale", "Garissa", "Kericho", "Embu",
    "Kampala", "Dar es Salaam", "Kigali", "Addis Ababa", "Johannesburg", "Lagos", "London", "Remote"
]

KENYA_COUNTIES = [
    "Nairobi", "Mombasa", "Kisumu", "Nakuru", "Uasin Gishu", "Kiambu", "Machakos", "Kajiado",
    "Nyeri", "Meru", "Kakamega", "Kilifi", "Bungoma", "Kericho", "Kisii", "Murang'a", "Embu", "Laikipia"
]


def verify_token(x_ai_token: Optional[str]):
    if AI_SERVICE_TOKEN and x_ai_token != AI_SERVICE_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid AI service token")


def clean_text(raw: str) -> str:
    return raw.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore").strip()


def extract_docx_bytes(raw_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paragraphs = []
    for para in root.iter(f"{ns}p"):
        texts = [node.text for node in para.iter(f"{ns}t") if node.text]
        if texts:
            paragraphs.append("".join(texts))
    return clean_text("\n".join(paragraphs))


def read_cv_bytes(b64_data: str, filename: str) -> str:
    try:
        raw = base64.b64decode(b64_data)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 CV content")

    ext = os.path.splitext(filename.strip())[1].lower()

    if ext == ".pdf":
        with fitz.open(stream=raw, filetype="pdf") as doc:
            return clean_text("\n".join(page.get_text("text") for page in doc))

    if ext == ".docx":
        return extract_docx_bytes(raw)

    if ext == ".txt":
        return clean_text(raw.decode("utf-8", errors="ignore"))

    raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")


def read_cv_file(file_ref: str) -> str:
    safe_name = os.path.basename(file_ref.strip())
    path = os.path.join(CV_STORAGE, safe_name)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"CV file not found: {safe_name}")

    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        with fitz.open(path) as doc:
            return clean_text("\n".join(page.get_text("text") for page in doc))

    if ext == ".docx":
        with open(path, "rb") as f:
            return extract_docx_bytes(f.read())

    if ext == ".txt":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return clean_text(f.read())

    raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")


def match_skill_list(text: str, skill_pool: List[str]) -> List[str]:
    found = []
    seen = set()
    for skill in skill_pool:
        key = skill.lower()
        if key in seen:
            continue
        pattern = r"(?<![A-Za-z0-9])" + re.escape(skill) + r"(?![A-Za-z0-9])"
        if re.search(pattern, text, flags=re.IGNORECASE):
            seen.add(key)
            found.append(skill)
    return found


def classify_job_categories(text: str, skills: List[str]) -> Dict[str, str]:
    combined = (text + " " + " ".join(skills)).lower()
    scores: Dict[str, int] = {}

    for category, keywords in JOB_CATEGORIES.items():
        score = 0
        for kw in keywords:
            pattern = r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])"
            hits = len(re.findall(pattern, combined))
            if hits > 0:
                score += min(hits, 3)
        if score > 0:
            scores[category] = score

    if not scores:
        return {
            "primary_category": "General & Operations",
            "secondary_category": "",
        }

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    primary = ranked[0][0]
    secondary = ranked[1][0] if len(ranked) > 1 else ""
    return {
        "primary_category": primary,
        "secondary_category": secondary,
    }


def extract_education_details(text: str) -> Dict[str, str]:
    level = ""
    degree_title = ""
    institution = ""
    grad_year = ""

    level_patterns = [
        (r"\b(Ph\.?D|Doctorate|Doctor of Philosophy)\b", "PhD / Doctorate"),
        (r"\b(Master(?:'s)?|M\.?Sc|M\.?B\.?A|M\.?A\.?)\b", "Master's Degree"),
        (r"\b(Bachelor(?:'s)?|B\.?Sc|B\.?A\.?|B\.?Com|B\.?Tech|B\.?Eng|BBIT)\b", "Bachelor's Degree"),
        (r"\b(Higher National Diploma|HND)\b", "Higher National Diploma (HND)"),
        (r"\b(Diploma)\b", "Diploma"),
        (r"\b(Certificate|KCSE)\b", "Certificate"),
    ]
    for pattern, label in level_patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            level = label
            break

    degree_regex = re.compile(
        r"((?:Bachelor|Master|Doctor|Ph\.?D|Diploma|Higher National Diploma|Certificate|B\.?Sc|B\.?A|B\.?Com|BBIT|M\.?Sc|MBA)"
        r"(?:\s+(?:of|in))?\s+[A-Za-z0-9&(),/\- ]{3,85})",
        flags=re.IGNORECASE
    )
    deg_match = degree_regex.search(text)
    if deg_match:
        degree_title = re.sub(r"\s+", " ", deg_match.group(1)).strip(" ,.-")

    inst_regex = re.compile(
        r"([A-Z][A-Za-z0-9&'.,\- ]{2,70}?\b(?:University|College|Polytechnic|Institute|Academy|School of [A-Za-z ]+))",
        flags=re.MULTILINE
    )
    inst_match = inst_regex.search(text)
    if inst_match:
        institution = re.sub(r"\s+", " ", inst_match.group(1)).strip(" ,.-")

    edu_section = ""
    sec_match = re.search(r"(?:EDUCATION|ACADEMIC|QUALIFICATIONS)(.{0,500})", text, flags=re.IGNORECASE | re.DOTALL)
    if sec_match:
        edu_section = sec_match.group(1)
    search_zone = edu_section if edu_section else text
    years = re.findall(r"\b(199\d|20[0-2]\d)\b", search_zone)
    if years:
        grad_year = max(years)

    return {
        "education": degree_title if degree_title else level,
        "education_level": level,
        "degree_title": degree_title,
        "institution": institution,
        "graduation_year": grad_year,
    }


def extract_contacts(text: str) -> Dict[str, str]:
    email_match = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    phone_match = re.search(r"(\+?\d{1,3}[\s\-]?\(?\d{2,4}\)?[\s\-]?\d{3}[\s\-]?\d{3,4}|\b0[17]\d{8}\b)", text)
    linkedin_match = re.search(r"(https?://(?:www\.)?linkedin\.com/in/[A-Za-z0-9\-_%]+/?|linkedin\.com/in/[A-Za-z0-9\-_%]+/?)", text, flags=re.IGNORECASE)
    portfolio_match = re.search(r"(https?://(?:www\.)?(?:github\.com/[A-Za-z0-9\-_]+|[A-Za-z0-9\-]+\.(?:me|dev|io|tech|co\.ke|com|org)(?:/[^\s]*)?))", text, flags=re.IGNORECASE)

    portfolio_url = ""
    if portfolio_match:
        candidate = portfolio_match.group(1)
        if "linkedin.com" not in candidate.lower():
            portfolio_url = candidate

    return {
        "email": email_match.group(0) if email_match else "",
        "phone": phone_match.group(0).strip() if phone_match else "",
        "linkedin": linkedin_match.group(0).strip() if linkedin_match else "",
        "portfolio": portfolio_url,
    }


def extract_address_details(text: str) -> Dict[str, str]:
    address = ""
    city = ""
    county = ""
    country = ""

    po_match = re.search(r"(P\.?\s*O\.?\s*Box\s+\d+(?:\s*[-–]\s*\d+)?(?:,\s*[A-Za-z ]+)?)", text, flags=re.IGNORECASE)
    addr_label = re.search(r"(?:Address|Location|Residence)\s*[:\-]\s*([^\n]{4,90})", text, flags=re.IGNORECASE)

    if addr_label:
        address = addr_label.group(1).strip(" ,.")
    elif po_match:
        address = po_match.group(1).strip(" ,.")

    for c in KENYA_AND_REGIONAL_CITIES:
        if re.search(r"\b" + re.escape(c) + r"\b", text, flags=re.IGNORECASE):
            city = c
            break

    for ct in KENYA_COUNTIES:
        if re.search(r"\b" + re.escape(ct) + r"(?:\s+County)?\b", text, flags=re.IGNORECASE):
            county = ct
            break

    for country_name in ["Kenya", "Uganda", "Tanzania", "Rwanda", "Ethiopia", "South Africa", "Nigeria", "United Kingdom", "United States"]:
        if re.search(r"\b" + re.escape(country_name) + r"\b", text, flags=re.IGNORECASE):
            country = country_name
            break

    if not country and city in ["Nairobi", "Mombasa", "Kisumu", "Nakuru", "Eldoret", "Thika", "Kiambu", "Machakos", "Nyeri", "Meru", "Kakamega"]:
        country = "Kenya"

    if not address and city:
        address = ", ".join(part for part in [city, county, country] if part)

    return {
        "address": address,
        "city": city,
        "county": county,
        "country": country,
    }


def extract_experience_years(text: str) -> int:
    matches = re.findall(r"(\d{1,2})\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|work)?", text, flags=re.IGNORECASE)
    years = [int(m) for m in matches if 0 < int(m) <= 40]
    return max(years) if years else 0


@app.get("/health")
def health():
    return {"status": "ok", "storage": CV_STORAGE}


@app.post("/extract")
async def extract_cv(request: Request, x_ai_token: Optional[str] = Header(default=None)):
    verify_token(x_ai_token)
    try:
        data = await request.json()
    except Exception:
        data = {}

    target = str(data.get("file_path") or data.get("filename") or data.get("path") or "").strip()
    file_b64 = str(data.get("file_content_b64") or "").strip()

    if file_b64:
        text = read_cv_bytes(file_b64, target or "cv.pdf")
    elif target:
        text = read_cv_file(target)
    else:
        raise HTTPException(status_code=400, detail="Missing file_path or file_content_b64")

    tech_skills = match_skill_list(text, TECHNICAL_SKILLS)
    soft_skills = match_skill_list(text, SOFT_SKILLS)
    all_skills = tech_skills + [s for s in soft_skills if s not in tech_skills]

    categories = classify_job_categories(text, all_skills)
    edu = extract_education_details(text)
    contacts = extract_contacts(text)
    loc = extract_address_details(text)
    exp_years = extract_experience_years(text)

    return {
        "ok": True,
        "filename": os.path.basename(target) if target else "cv.pdf",
        "extracted_text": text,
        "text": text,
        # Categorization & Skills
        "primary_category": categories["primary_category"],
        "secondary_category": categories["secondary_category"],
        "skills": all_skills,
        "technical_skills": tech_skills,
        "soft_skills": soft_skills,
        # Education
        "education": edu["education"],
        "education_level": edu["education_level"],
        "degree_title": edu["degree_title"],
        "institution": edu["institution"],
        "graduation_year": edu["graduation_year"],
        # Experience
        "experience_years": exp_years,
        # Contacts
        "email": contacts["email"],
        "phone": contacts["phone"],
        "linkedin": contacts["linkedin"],
        "portfolio": contacts["portfolio"],
        # Address / Location
        "address": loc["address"],
        "city": loc["city"],
        "county": loc["county"],
        "country": loc["country"],
    }


@app.post("/match")
async def match_cv(request: Request, x_ai_token: Optional[str] = Header(default=None)):
    verify_token(x_ai_token)
    try:
        data = await request.json()
    except Exception:
        data = {}

    cv_text = clean_text(str(data.get("cv_text") or ""))
    file_path = str(data.get("file_path") or data.get("filename") or "").strip()
    file_b64 = str(data.get("file_content_b64") or "").strip()

    if not cv_text and file_b64:
        cv_text = read_cv_bytes(file_b64, file_path or "cv.pdf")
    elif not cv_text and file_path:
        cv_text = read_cv_file(file_path)

    raw_req = data.get("required_skills") or []
    raw_pref = data.get("preferred_skills") or []
    req_skills = [str(s).strip() for s in raw_req if str(s).strip()] if isinstance(raw_req, list) else []
    pref_skills = [str(s).strip() for s in raw_pref if str(s).strip()] if isinstance(raw_pref, list) else []

    job_combined = "\n".join(
        part for part in [
            str(data.get("job_title") or ""),
            str(data.get("job_description") or ""),
            str(data.get("job_requirements") or ""),
            str(data.get("job_text") or ""),
            ", ".join(req_skills),
            ", ".join(pref_skills),
        ]
        if part.strip()
    ).strip()

    if not cv_text or not job_combined:
        return {
            "ok": True,
            "match_score": 0.0,
            "score": 0.0,
            "matched_required_skills": [],
            "missing_required_skills": req_skills,
            "summary": "Insufficient text provided to compute match score.",
        }

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform([cv_text, job_combined])
        tfidf_sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    except ValueError:
        tfidf_sim = 0.0

    matched_req = []
    missing_req = []
    for skill in req_skills:
        pattern = r"(?<![A-Za-z0-9])" + re.escape(skill) + r"(?![A-Za-z0-9])"
        if re.search(pattern, cv_text, flags=re.IGNORECASE):
            matched_req.append(skill)
        else:
            missing_req.append(skill)

    if req_skills:
        skill_ratio = len(matched_req) / len(req_skills)
        final_score = round(((tfidf_sim * 0.55) + (skill_ratio * 0.45)) * 100, 2)
        summary = f"Matched {len(matched_req)} of {len(req_skills)} required skills ({final_score}% overall fit)."
    else:
        final_score = round(tfidf_sim * 100, 2)
        summary = f"Semantic profile similarity score: {final_score}%."

    return {
        "ok": True,
        "match_score": final_score,
        "score": final_score,
        "matched_required_skills": matched_req,
        "missing_required_skills": missing_req,
        "summary": summary,
    }
