Project Overview

This project provides a resume analysis and extraction system using OCR and NLP.
It supports extracting text from PDF files, analyzing content using a fine-tuned DistilBERT model, and running an interactive Streamlit web app for real-time inference.

Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

macOS / Linux
python3 -m venv venv
source venv/bin/activate

2️⃣ Install Dependencies

After activating the environment, run:

pip install -r requirements.txt

✔ No Conflicts?

The following libraries can coexist without conflict:

pdfplumber
pytesseract
Pillow
numpy
torch
transformers
sentence-transformers
streamlit
scikit-learn


➡️ These libraries are commonly used together for PDF processing, OCR, NLP, and ML pipelines.
If any conflict occurs, it usually comes from torch version — but pip handles it automatically.


📘 model.ipynb (Model Training Explanation)

model.ipynb contains:

Data loading using your resume_merged dataset

Preprocessing and cleaning

Tokenization using DistilBERT tokenizer

Fine-tuning DistilBERT for resume understanding

Saving the trained model (model/)

Model is saved and later used by main.py for inference.

▶️ main.py (Application Logic)

main.py performs:

Loading the trained DistilBERT model

Using pdfplumber/pytesseract for extracting text

Embedding generation (sentence-transformers)

Classification / matching via scikit-learn utilities

Running the Streamlit app (streamlit run main.py)

🌐 Running the Streamlit App

Activate environment, then run:

Windows
streamlit run main.py

macOS / Linux
streamlit run main.py


Streamlit will open automatically in your browser (usually at http://localhost:8501).

