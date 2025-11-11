import os
import io
import numpy as np
import streamlit as st
from PyPDF2 import PdfReader
from dotenv import load_dotenv
import google.generativeai as genai
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# 1️⃣ Load Environment Variables
# -------------------------------
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# -------------------------------
# 2️⃣ Helper Functions
# -------------------------------
def extract_text_from_pdf(pdf_file):
    pdf_reader = PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def split_text(text, chunk_size=1000):
    """Split text into chunks of fixed size."""
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

def get_embeddings(text_list, model="text-embedding-004"):
    """Get embeddings for text chunks using Gemini embedding model."""
    embeddings = []
    for text in text_list:
        result = genai.embed_content(model=model, content=text)
        embeddings.append(result["embedding"])
    return np.array(embeddings)

def semantic_search(query, text_chunks, embeddings, model="text-embedding-004", top_k=3):
    """Find top-k similar text chunks to the query."""
    query_embedding = genai.embed_content(model=model, content=query)["embedding"]
    query_embedding = np.array(query_embedding).reshape(1, -1)

    similarities = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = similarities.argsort()[-top_k:][::-1]

    top_texts = [text_chunks[i] for i in top_indices]
    return top_texts

def generate_answer(query, relevant_texts):
    """Generate final answer using Gemini model based on top semantic matches."""
    context = "\n\n".join(relevant_texts)
    prompt = f"Use the following context to answer:\n\n{context}\n\nQuestion: {query}"
    model = genai.GenerativeModel("models/gemini-2.5-pro")
    response = model.generate_content(prompt)
    return response.text

# -------------------------------
# 3️⃣ Streamlit UI
# -------------------------------
st.set_page_config(page_title="PDF Chatbot", page_icon="📄", layout="centered")
st.title("📘 PDF Chatbot using Google Gemini + Semantic Search")

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file:
    st.info("Extracting text and preparing embeddings... please wait ⏳")

    # Step 1: Extract text
    pdf_text = extract_text_from_pdf(uploaded_file)

    # Step 2: Split and embed
    text_chunks = split_text(pdf_text)
    embeddings = get_embeddings(text_chunks)

    st.success("✅ PDF processed successfully! You can now ask questions.")

    # Step 3: Ask question
    user_query = st.text_input("Ask a question about the PDF:")
    if st.button("Get Answer") and user_query:
        with st.spinner("Thinking... 💡"):
            relevant_texts = semantic_search(user_query, text_chunks, embeddings)
            answer = generate_answer(user_query, relevant_texts)

        st.subheader("📜 Answer:")
        st.write(answer)
