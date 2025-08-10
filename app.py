from flask import Flask, request, render_template
import pandas as pd
import joblib
import re
import scipy.sparse
from sklearn.metrics.pairwise import cosine_similarity
import pdfplumber
import docx

app = Flask(__name__)

# ===== Load Data & Models =====
jobs_df = pd.read_csv("jobs_df.csv")

# Fill missing values to avoid blank outputs
jobs_df['skills'] = jobs_df['skills'].fillna("Not specified")
jobs_df['jobdescription'] = jobs_df['jobdescription'].fillna("No description available")

vectorizer = joblib.load("model/vectorizer.pkl")
job_vectors = scipy.sparse.load_npz("model/job_vectors.npz")



def clean_text(text):
    """Lowercase, remove URLs, punctuation, and extra spaces."""
    text = text.lower()
    text = re.sub(r'http\S+|www.\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    return re.sub(r'\s+', ' ', text).strip()


def clean_job_description(desc):
    """Remove redundant phrases and extra spaces from job descriptions."""
    if isinstance(desc, str):
        desc = re.sub(r'send me jobs like this', '', desc, flags=re.IGNORECASE)
        desc = re.sub(r'job description', '', desc, flags=re.IGNORECASE)
        desc = re.sub(r'\s+', ' ', desc).strip()
        return desc
    return desc


def extract_text_from_pdf(file):
    """Extract text from a PDF file."""
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + " "
    return text.strip()


def extract_text_from_docx(file):
    """Extract text from a DOCX file."""
    doc = docx.Document(file)
    return " ".join([para.text for para in doc.paragraphs if para.text.strip()]).strip()


# ===== Routes =====
@app.route('/', methods=['GET', 'POST'])
def index():
    recommendations = []
    error = None

    if request.method == 'POST':
        resume_text = request.form.get('resume', '').strip()
        resume_file = request.files.get('resume_file')

        # Priority: File upload > Text input
        if resume_file and resume_file.filename != '':
            try:
                if resume_file.filename.lower().endswith('.pdf'):
                    resume_text = extract_text_from_pdf(resume_file)
                elif resume_file.filename.lower().endswith('.docx'):
                    resume_text = extract_text_from_docx(resume_file)
                else:
                    error = "Only PDF and DOCX files are supported."
            except Exception as e:
                error = f"Error reading file: {str(e)}"
        elif not resume_text:
            error = "Please paste your resume text or upload a file."

        # Only run recommendation if no errors
        if not error:
            resume_cleaned = clean_text(resume_text)
            resume_vec = vectorizer.transform([resume_cleaned])
            sim_scores = cosine_similarity(resume_vec, job_vectors).flatten()

            top_indices = sim_scores.argsort()[-5:][::-1]
            rec_df = jobs_df.iloc[top_indices][['jobtitle', 'company', 'skills', 'jobdescription']].copy()

            # Format text fields
            rec_df['jobtitle'] = rec_df['jobtitle'].apply(
                lambda x: x.title() if isinstance(x, str) and x.strip() else "Unknown Title"
            )
            rec_df['company'] = rec_df['company'].apply(
                lambda x: x.title() if isinstance(x, str) and x.strip() else "Unknown Company"
            )
            rec_df['skills'] = rec_df['skills'].apply(
                lambda x: x.title() if isinstance(x, str) and x.strip() else "Not specified"
            )
            rec_df['jobdescription'] = rec_df['jobdescription'].apply(clean_job_description)
            rec_df['jobdescription'] = rec_df['jobdescription'].apply(
                lambda x: x[0].upper() + x[1:] if isinstance(x, str) and x.strip() else "No description available"
            )

            # Convert to list of dicts for Jinja
            recommendations = rec_df.to_dict(orient='records')

    return render_template('index.html', recommendations=recommendations, error=error)


if __name__ == '__main__':
    app.run(debug=True)
