import math
from collections import defaultdict

# --- 1. DATASETS & ALIASES ---
SKILL_ALIASES = {
    "python": "python", "pyhton": "python", "java": "java", "javascript": "javascript", 
    "javascrpit": "javascript", "js": "javascript", "typescript": "typescript", 
    "typescrpit": "typescript", "c++": "cpp", "cpp": "cpp", "r": "r", "kotlin": "kotlin", 
    "machinelearning": "machine_learning", "machine learning": "machine_learning", 
    "ml": "machine_learning", "sklearn": "machine_learning", "deeplearning": "deep_learning", 
    "deep learning": "deep_learning", "deep-learning": "deep_learning", "tensorflow": "tensorflow", 
    "pytorch": "pytorch", "keras": "keras", "nlp": "nlp", "bert": "bert", "xgboost": "xgboost", 
    "feature engineering": "feature_engineering", "statistics": "statistics", "stats": "statistics", 
    "regression": "regression", "clustering": "clustering", "data-viz": "data_visualization", 
    "data visualization": "data_visualization", "matplotlib": "data_visualization", 
    "tableau": "data_visualization", "power-bi": "data_visualization", "power bi": "data_visualization", 
    "pandas": "pandas", "numpy": "numpy", "react": "react", "reacts": "react", "reactjs": "react", 
    "vue": "vue", "vue.js": "vue", "vuejs": "vue", "redux": "redux", "tailwind": "tailwind", 
    "html/css": "html_css", "html css": "html_css", "html": "html_css", "css": "html_css", 
    "jest": "jest", "graphql": "graphql", "nodejs": "nodejs", "node.js": "nodejs", "flask": "flask", 
    "spring boot": "spring_boot", "springboot": "spring_boot", "rest api": "rest_api", 
    "rest": "rest_api", "restapi": "rest_api", "microservices": "microservices", "sql": "sql", 
    "mysql": "mysql", "postgresql": "postgresql", "postgres": "postgresql", "mongodb": "mongodb", 
    "redis": "redis", "docker": "docker", "kubernetes": "kubernetes", "kubernates": "kubernetes", 
    "k8s": "kubernetes", "ci/cd": "ci_cd", "cicd": "ci_cd", "aws": "aws", "android": "android", 
    "firebase": "firebase", "algorithms": "algorithms", "algoritms": "algorithms", 
    "data structure": "data_structures", "data structures": "data_structures", 
    "competitive programming": "competitive_programming", "ui/ux": "ui_ux", "figma": "figma"
}

resumes = [
    {"name": "Arjun Sharma", "skills": "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"},
    {"name": "Priya Nair", "skills": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"},
    {"name": "Rahul Gupta", "skills": "Java, Spring Boot, MySql, Microservices, Docker, kubernates"},
    {"name": "Sneha Patel", "skills": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"},
    {"name": "Vikram Singh", "skills": "C++, Algoritms, Data Structure, competitive programming, python"},
    {"name": "Ananya Krishnan", "skills": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"},
    {"name": "Karan Mehta", "skills": "Python, Sklearn, XGBoost, feature engineering, SQL, tableau"},
    {"name": "Deepika Rao", "skills": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"},
    {"name": "Aditya Kumar", "skills": "Reactjs, TypeScript, GraphQL, redux, tailwind, nodejs, jest"},
    {"name": "Meera Iyer", "skills": "python, R, statistics, ML, regression, clustering, Power-BI"}
]

jds = [
    {"id": "JD-1", "company": "Kakao", "role": "ML Engineer", "skills": "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization, NLP, BERT, Feature Engineering, Statistics"},
    {"id": "JD-2", "company": "Naver", "role": "Backend Engineer", "skills": "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes, REST API, CI/CD, Redis"},
    {"id": "JD-3", "company": "Line", "role": "Frontend Engineer", "skills": "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS, Node.js, GraphQL, Redux, Jest, AWS"}
]

# --- 2. NORMALIZATION & DEDUPLICATION ---
def normalize_skills(skill_string):
    tokens = [s.strip().lower() for s in skill_string.split(',')]
    canonical_skills = []
    seen = set()
    for token in tokens:
        if token in SKILL_ALIASES:
            canonical = SKILL_ALIASES[token]
            if canonical not in seen:
                seen.add(canonical)
                canonical_skills.append(canonical)
    return canonical_skills

resume_data = []
vocab_set = set()

# ONLY use resumes for vocabulary construction
for r in resumes:
    norm_skills = normalize_skills(r["skills"])
    resume_data.append({"name": r["name"], "skills": norm_skills})
    vocab_set.update(norm_skills)

# --- 3. BUILD SHARED VOCABULARY ---
vocabulary = sorted(list(vocab_set))

# --- 4. CALCULATE IDF ---
df = defaultdict(int)

for r in resume_data:
    for skill in set(r["skills"]):
        df[skill] += 1

idf = {}
for skill in vocabulary:
    # Safeguard: df should theoretically never be 0 for a vocab word built from resumes, 
    # but math.log handles > 0 perfectly.
    idf[skill] = math.log(10 / df[skill])

# --- 5. BUILD TF-IDF VECTORS FOR RESUMES ---
for r in resume_data:
    r["vector"] = [0.0] * len(vocabulary)
    r["norm"] = 0.0
    N = len(r["skills"])
    
    if N > 0:
        tf = 1.0 / N
        sq_norm = 0.0
        for i, skill in enumerate(vocabulary):
            if skill in r["skills"]:
                val = tf * idf[skill]
                r["vector"][i] = val
                sq_norm += val * val
        r["norm"] = math.sqrt(sq_norm)

# --- 6. BUILD BINARY VECTORS FOR JDs ---
for jd in jds:
    jd_skills = set(normalize_skills(jd["skills"]))
    jd["vector"] = [0.0] * len(vocabulary)
    sq_norm = 0.0
    
    for i, skill in enumerate(vocabulary):
        if skill in jd_skills:
            jd["vector"][i] = 1.0
            sq_norm += 1.0
    jd["norm"] = math.sqrt(sq_norm)

# --- 7. COMPUTE COSINE SIMILARITY & RANK ---
for jd in jds:
    scores = []
    
    for r in resume_data:
        dot_product = sum(r["vector"][i] * jd["vector"][i] for i in range(len(vocabulary)))
        
        # Safeguard against division by zero
        if r["norm"] > 0 and jd["norm"] > 0:
            sim = dot_product / (r["norm"] * jd["norm"])
        else:
            sim = 0.0
            
        scores.append((r["name"], sim))
    
    # Sort by Score (Desc) -> then Name alphabetically (Asc) to break ties
    scores.sort(key=lambda x: (-x[1], x[0]))
    
    # Exact Output Formatting
    print(f"{jd['id']} - {jd['company']} ({jd['role']})")
    top_3 = scores[:3]
    formatted = [f"{name}({score:.2f})" for name, score in top_3]
    print(", ".join(formatted) + "\n")