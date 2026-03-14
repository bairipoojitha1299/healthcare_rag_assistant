import streamlit as st
from groq import Groq
from sentence_transformers import SentenceTransformer
import faiss
from pypdf import PdfReader
import numpy as np

st.title("Healthcare RAG Assistant")

api_key = st.text_input("Enter Groq API Key", type="password")

if not api_key:
    st.stop()

client = Groq(api_key=api_key)

model = SentenceTransformer("all-MiniLM-L6-v2")

uploaded_file = st.file_uploader("Upload Healthcare PDF")

documents = []

if uploaded_file:
    reader = PdfReader(uploaded_file)

    for page in reader.pages:
        documents.append(page.extract_text())

    embeddings = model.encode(documents)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    question = st.text_input("Ask a question about the document")

    if st.button("Ask"):

        query_embedding = model.encode([question])

        D, I = index.search(np.array(query_embedding), k=2)

        context = ""

        for idx in I[0]:
            context += documents[idx]

        prompt = f"""
Use the following context to answer the healthcare question.

Context:
{context}

Question:
{question}
"""

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}]
        )

        st.write(response.choices[0].message.content)