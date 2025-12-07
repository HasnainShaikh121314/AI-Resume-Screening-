import streamlit as st
import json
import tempfile
from main import evaluate_resume


st.set_page_config(page_title="AI Resume Matching", layout="wide")

st.title("📄 AI Resume–Job Matching System")
st.write("Upload your Resume (PDF). The system will automatically load job criteria from criteria.json.")

# ------- Upload Resume -------
resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

# ------- Automatically load job criteria -------
CRITERIA_PATH = "criteria.json"

if resume_file:

    # Save resume temporarily
    temp_resume = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    temp_resume.write(resume_file.read())
    temp_resume_path = temp_resume.name

    st.info("Processing resume… Please wait.")

    # Run evaluation
    output = evaluate_resume(temp_resume_path, CRITERIA_PATH)

    st.success("Resume processed successfully!")

    # -------- Display Results --------
    st.subheader("📊 Match Results")

    st.metric("Overall Match Score", f"{output['match_score']} %")
   

    # -------- Eligibility Message --------
    score = output["match_score"]

    st.write("### 🎯 Eligibility Result")

    if score < 50:
        st.error("❌ **Not Eligible** — Your profile does not match the job requirements.")
    elif 50 <= score <= 70:
        st.warning("⚠ **Partially Fit** — You meet some requirements but improvements are needed.")
    else:
        st.success("✅ **Perfect Fit** — Your resume strongly matches the job requirements!")


else:
    st.warning("Please upload your Resume (PDF) to continue.")
