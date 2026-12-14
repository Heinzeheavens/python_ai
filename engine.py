import re, json, os
from pathlib import Path
import fitz
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
SKILLS={'python','php','javascript','java','c++','c#','sql','mysql','postgresql','html','css','bootstrap','react','node.js','django','flask','fastapi','machine learning','data analysis','pandas','scikit-learn','excel','power bi','tableau','networking','linux','windows server','cybersecurity','wireshark','communication','leadership','project management','git','docker','aws'}
def extract_text(path):
    ext=Path(path).suffix.lower()
    if ext=='.pdf':
        with fitz.open(path) as doc: return '\n'.join(p.get_text() for p in doc)
    if ext=='.docx':
        d=Document(path); return '\n'.join(p.text for p in d.paragraphs)
    raise ValueError('Only PDF and DOCX are supported')
def analyze_text(text):
    clean=re.sub(r'[ \t]+',' ',text)
    emails=list(dict.fromkeys(re.findall(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',clean)))
    phones=list(dict.fromkeys(re.findall(r'(?:\+?\d[\d\s().-]{7,}\d)',clean)))
    lower=clean.lower()
    skills=sorted(s for s in SKILLS if re.search(r'(?<![\w+#])'+re.escape(s)+r'(?![\w+#])',lower))
    sections={}
    for label,patterns in {'education':['education','academic','university','college'],'experience':['experience','employment','work history'],'certifications':['certification','certificate','licence']}.items():
        sections[label]=any(p in lower for p in patterns)
    words=len(clean.split())
    suggestions=[]
    if not emails:suggestions.append('Add a professional email address.')
    if not sections['experience']:suggestions.append('Add a clearly labelled work experience section.')
    if not sections['education']:suggestions.append('Add an education section.')
    if words<150:suggestions.append('Consider adding more detail about achievements and responsibilities.')
    quality=min(100,round((20 if emails else 0)+(20 if sections['education'] else 0)+(25 if sections['experience'] else 0)+(20 if skills else 0)+(15 if words>=250 else words/250*15),1))
    return {'emails':emails,'phones':phones,'skills':skills,'sections':sections,'word_count':words,'quality_score':quality,'suggestions':suggestions,'text_preview':clean[:4000]}
def match(cv_text, job_text, required_skills=None):
    required=set(s.lower() for s in (required_skills or []))
    found=set(analyze_text(cv_text)['skills'])
    if required:
        skills=100*len(required & found)/len(required)
    else:
        try: skills=float(cosine_similarity(TfidfVectorizer(stop_words='english').fit_transform([cv_text,job_text]))[0,1]*100)
        except ValueError: skills=0.0
    try:
        matrix=TfidfVectorizer(stop_words='english').fit_transform([cv_text,job_text])
        semantic=float(cosine_similarity(matrix[0:1],matrix[1:2])[0,0]*100)
    except ValueError: semantic=0.0
    score=round(.7*skills+.3*semantic,2)
    return {'overall_score':score,'skills_score':round(skills,2),'text_similarity':round(semantic,2),'matched_skills':sorted(required&found),'missing_skills':sorted(required-found),'notice':'Decision-support score only; a human recruiter must review the candidate.'}
