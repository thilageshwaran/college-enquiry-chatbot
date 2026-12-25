import requests
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL = "llama3.2"

st.title("College enquiry chatbot")


@st.cache_resource
def load_data():
    with open("college_info.txt", encoding="utf-8") as f:
        chunks = [c.strip() for c in f.read().split("\n\n") if c.strip()]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    return chunks, vectorizer, vectorizer.fit_transform(chunks)


def find_context(question, k=3):
    chunks, vectorizer, matrix = load_data()
    scores = cosine_similarity(vectorizer.transform([question]), matrix)[0]
    best = scores.argsort()[::-1][:k]
    return "\n\n".join(chunks[i] for i in best if scores[i] > 0)


def ask_model(question, context):
    prompt = (
        "You answer college enquiries. Use only the information below. "
        "If the answer is not there, say: Please contact the college office.\n\n"
        f"Information:\n{context}\n\nQuestion: {question}"
    )
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": MODEL, "prompt": prompt, "stream": False},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["response"]


if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["text"])

question = st.chat_input("Ask about courses, admission, hostel...")
if question:
    st.chat_message("user").write(question)
    context = find_context(question)
    if any(w in question.lower() for w in ("fee", "fees", "tuition", "cost")):
        answer = "For fee details, please contact the college office."
    elif not context:
        answer = "Please contact the college office."
    else:
        try:
            answer = ask_model(question, context)
        except requests.RequestException:
            answer = "The AI model isn't responding. Check that Ollama is running."
    st.chat_message("assistant").write(answer)
    st.session_state.messages += [
        {"role": "user", "text": question},
        {"role": "assistant", "text": answer},
    ]