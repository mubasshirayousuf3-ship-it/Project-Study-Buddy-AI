
import os
import json
import re
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from google.genai import types
# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="Study Buddy AI",
    page_icon="📚",
    layout="wide"
)

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    st.error("Gemini API key missing. Check your .env file.")
    st.stop()

client = genai.Client(api_key=API_KEY)
MODEL = "gemini-3.5-flash-lite"

# ---------------- SESSION STATE ----------------

defaults = {
    "questions": [],
    "answers": {},
    "current": 0,
    "submitted": False
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ---------------- DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: #F5F6FC;
}
.hero {
    background: linear-gradient(120deg,#34266F,#7766D9);
    padding: 28px;
    border-radius: 18px;
    color: white;
    text-align: center;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-radius: 14px;
}
.stButton button {
    border-radius: 10px;
    min-height: 42px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>📚 Study Buddy AI</h1>
<p>Your Intelligent Learning Companion</p>
</div>
""", unsafe_allow_html=True)

# ---------------- MENU ----------------

option = st.sidebar.selectbox(
    "📚 Study Buddy Menu",
    ["Home", "PDF Summary", "Generate MCQs", "Take a Quiz", "Flashcards", "💬 Chat with PDF"]
)
# ---------------- PDF EXTRACTION ----------------

def extract_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    return "\n".join(
        page.extract_text() or ""
        for page in reader.pages
    )

# Generate embeddings for text chunks
def create_embeddings(chunks):
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=chunks
    )
    return [item.values for item in result.embeddings]
# Split PDF text into smaller chunks
def split_text(text, chunk_size=1000, overlap=100):
    chunks = []

    for i in range(0, len(text), chunk_size - overlap):
        chunk = text[i:i + chunk_size]
        chunks.append(chunk)

    return chunks
# ---------------- GENERATE QUESTIONS ----------------

def generate_questions(text):

    prompt = f"""
Create exactly 10 educational MCQs from this material.

Return ONLY valid JSON:
{{
 "questions": [
  {{
   "question": "Question",
   "options": {{
    "A": "Option A",
    "B": "Option B",
    "C": "Option C",
    "D": "Option D"
   }},
   "answer": "A",
   "explanation": "Explanation"
  }}
 ]
}}

Rules:
- Four options per question.
- Exactly one correct answer.
- Answer must be A, B, C or D.
- Use only the supplied study material.
- Do not include answers outside JSON.

STUDY MATERIAL:
{text[:15000]}
"""

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    raw = response.text.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$",
                 "", raw, flags=re.IGNORECASE)

    start = raw.find("{")
    end = raw.rfind("}") + 1

    if start < 0 or end <= start:
        raise ValueError("Invalid AI response.")

    data = json.loads(raw[start:end])
    questions = data["questions"]

    if len(questions) != 10:
        raise ValueError("AI did not generate 10 questions.")

    for q in questions:
        if not all(k in q for k in
                   ["question", "options", "answer", "explanation"]):
            raise ValueError("Incomplete question.")

        if set(q["options"]) != {"A", "B", "C", "D"}:
            raise ValueError("Each question needs four options.")

        if q["answer"] not in q["options"]:
            raise ValueError("Invalid correct answer.")

    return questions

# ---------------- QUIZ INTERFACE ----------------

def show_quiz():

    questions = st.session_state.questions

    if not questions:
        st.info("Generate a quiz first by uploading a study PDF.")
        return

    total = len(questions)

    if st.session_state.submitted:

        score = sum(
            st.session_state.answers.get(i) == q["answer"]
            for i, q in enumerate(questions)
        )

        percentage = score / total

        st.title("🏆 Your Quiz Results")
        st.metric("Final Score", f"{score}/{total}")
        st.progress(percentage)
        st.subheader(f"Your Result: {percentage:.0%}")

        if percentage >= .8:
            st.balloons()
            st.success("Excellent work! 🌟")
        elif percentage >= .5:
            st.success("Good effort! Keep practising.")
        else:
            st.info("Keep learning. You can improve!")

        st.subheader("Answer Review")

        for i, q in enumerate(questions):
            with st.container(border=True):
                st.markdown(f"**Q{i+1}. {q['question']}**")
                selected = st.session_state.answers.get(i)

                if selected == q["answer"]:
                    st.success("Correct!")
                else:
                    st.error(
                        f"Your answer: {selected or 'Not answered'}"
                    )
                    st.info(
                        f"Correct: {q['answer']}. "
                        f"{q['options'][q['answer']]}"
                    )

                st.caption(q["explanation"])

        if st.button("🔄 Generate New Quiz"):
            st.session_state.questions = []
            st.session_state.answers = {}
            st.session_state.current = 0
            st.session_state.submitted = False
            st.rerun()

        return

    index = st.session_state.current
    q = questions[index]

    st.title("🧠 Test Your Knowledge")
    st.progress((index + 1) / total)

    st.caption(f"Question {index+1} of {total}")

    with st.container(border=True):
        st.subheader(f"Question {index+1}")
        st.markdown(f"### {q['question']}")

        selected = st.radio(
            "Choose your answer:",
            ["A", "B", "C", "D"],
            format_func=lambda x: f"{x}. {q['options'][x]}",
            index=None,
            key=f"answer_{index}"
        )

    col1, col2 = st.columns(2)

    with col1:
        if index > 0 and st.button("⬅ Previous", use_container_width=True):
            if selected:
                st.session_state.answers[index] = selected
            st.session_state.current -= 1
            st.rerun()

    with col2:
        if index < total - 1:
            if st.button("Next Question ➡", use_container_width=True):
                if not selected:
                    st.warning("Please select an answer.")
                else:
                    st.session_state.answers[index] = selected
                    st.session_state.current += 1
                    st.rerun()
        else:
            if st.button("🏆 Submit Quiz", use_container_width=True):
                if not selected:
                    st.warning("Please select an answer.")
                else:
                    st.session_state.answers[index] = selected
                    st.session_state.submitted = True
                    st.rerun()

# ---------------- HOME ----------------

if option == "Home":
    st.title("Welcome to Study Buddy!")
    st.write("Your AI-powered learning platform.")

    col1, col2 = st.columns(2)
    col1.info("📖 PDF Summary\n\nGenerate simple study notes.")
    col2.info("🧠 AI MCQs\n\nCreate questions from PDFs.")

    col1.info("🃏 Flashcards\n\nRevise important concepts.")
    col2.info("🏆 Take a Quiz\n\nTest your knowledge.")

# ---------------- PDF SUMMARY ----------------

elif option == "PDF Summary":

    st.title("📖 AI PDF Summary")

    file = st.file_uploader("Upload PDF", type=["pdf"])

    if file:
        try:
            text = extract_pdf(file)

            if not text.strip():
                st.warning("No readable text found.")
            else:
                st.success("PDF uploaded successfully!")

                if st.button("Generate Summary"):
                    with st.spinner("Gemini is summarizing..."):
                        response = client.models.generate_content(
                            model=MODEL,
                            contents=(
                                "Summarize this study material using "
                                "clear headings and simple language:\n"
                                + text[:30000]
                            )
                        )
                    st.markdown(response.text)

        except Exception as e:
            st.error(f"PDF error: {e}")

# ---------------- GENERATE MCQS ----------------

elif option == "Generate MCQs":

    st.title("✨ AI MCQ Generator")
    file = st.file_uploader("Upload Study PDF", type=["pdf"])

    if file:
        try:
            text = extract_pdf(file)

            if not text.strip():
                st.warning("No readable PDF text found.")
            else:
                st.success("Study material uploaded!")

                if st.button("🚀 Generate Interactive Quiz"):
                    with st.spinner("AI is creating your questions..."):
                        questions = generate_questions(text)

                        st.session_state.questions = questions
                        st.session_state.answers = {}
                        st.session_state.current = 0
                        st.session_state.submitted = False

                    st.success("Your quiz is ready!")
                    st.rerun()

        except Exception as e:
            st.error(f"Generation error: {e}")

    if st.session_state.questions:
        st.divider()
        show_quiz()

# ---------------- TAKE QUIZ ----------------

elif option == "Take a Quiz":

    st.title("🏆 Take Your Quiz")
    show_quiz()

# ---------------- FLASHCARDS ----------------


elif option == "Flashcards":
    st.title("📚 AI Flashcards Generator")
    st.write("Create flashcards from your study PDF using AI.")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"],
        key="flashcard_pdf"
    )

    if uploaded_file:
        from pypdf import PdfReader

        reader = PdfReader(uploaded_file)
        pdf_text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

        if st.button("✨ Generate Flashcards"):
            with st.spinner("Creating your flashcards..."):

                prompt = f"""
                Create 10 useful study flashcards from this text.
                Return ONLY valid JSON in this format:
                [
                  {{"question": "What is AI?", "answer": "Artificial Intelligence"}}
                ]

                Study text:
                {pdf_text[:15000]}
                """

                try:
                    response = client.models.generate_content(
                        model=MODEL,
                        contents=prompt
                    )

                    import re
                    clean_text = re.sub(
                        r"```(?:json)?|```",
                        "",
                        response.text
                    ).strip()

                    cards = json.loads(clean_text)

                    st.session_state.flashcards = cards
                    st.session_state.flashcard_index = 0

                    st.success("Flashcards created successfully!")

                except Exception as e:
                    st.error(f"Could not generate flashcards: {e}")

    
if st.session_state.get("flashcards"):

    import random
    import html

    cards = st.session_state.flashcards

    if "flashcard_index" not in st.session_state:
        st.session_state.flashcard_index = 0

    if "flashcard_known" not in st.session_state:
        st.session_state.flashcard_known = set()

    if "flashcard_practice" not in st.session_state:
        st.session_state.flashcard_practice = set()

    index = st.session_state.flashcard_index
    total = len(cards)

    st.markdown("""
    <style>
    .study-card {
        background: linear-gradient(135deg, #3156B8, #713FC7);
        color: white;
        padding: 45px 25px;
        border-radius: 22px;
        text-align: center;
        min-height: 210px;
        box-shadow: 0 8px 22px rgba(0,0,0,0.15);
        animation: appear 0.4s ease;
    }
    .study-card h2, .study-card p {
        color: white !important;
    }
    .study-card p {
        font-size: 20px;
    }
    @keyframes appear {
        from {opacity: 0; transform: rotateY(70deg);}
        to {opacity: 1; transform: rotateY(0deg);}
    }
    </style>
    """, unsafe_allow_html=True)

    st.title("🎓 Interactive Flashcards")
    st.progress((index + 1) / total)
    st.caption(f"Card {index + 1} of {total}")

    question = html.escape(cards[index]["question"])
    answer = html.escape(cards[index]["answer"])

    revealed = st.session_state.get(
        f"revealed_{index}", False
    )

    if revealed:
        st.markdown(f"""
        <div class="study-card">
            <h2>💡 ANSWER</h2>
            <p>{answer}</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="study-card">
            <h2>❓ QUESTION</h2>
            <p>{question}</p>
            <p>Think before revealing!</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    if not revealed:
        if st.button("👀 Reveal Answer", use_container_width=True):
            st.session_state[f"revealed_{index}"] = True
            st.rerun()
    else:
        col1, col2 = st.columns(2)

        with col1:
            if st.button("✅ Know It", use_container_width=True):
                st.session_state.flashcard_known.add(index)
                st.session_state.flashcard_practice.discard(index)

        with col2:
            if st.button("🔄 Need Practice", use_container_width=True):
                st.session_state.flashcard_practice.add(index)
                st.session_state.flashcard_known.discard(index)

    st.write("")
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("⬅ Previous", disabled=index == 0):
            st.session_state.flashcard_index -= 1
            st.rerun()

    with col2:
        if st.button("🔀 Shuffle"):
            random.shuffle(st.session_state.flashcards)
            st.session_state.flashcard_index = 0
            st.rerun()

    with col3:
        if st.button("Next ➡", disabled=index == total - 1):
            st.session_state.flashcard_index += 1
            st.rerun()

    st.divider()
    st.subheader("📊 Learning Progress")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("✅ Know It", len(st.session_state.flashcard_known))

    with col2:
        st.metric("🔄 Need Practice", len(st.session_state.flashcard_practice))


# ---------------- PDF QUESTION & ANSWER ----------------

elif option == "💬 Chat with PDF":
    st.title("💬 Chat with Your PDF")
    st.write("Ask questions based on your uploaded study material.")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"],
        key="chat_pdf"
    )

    if uploaded_file:
        pdf_text = extract_pdf(uploaded_file)

        question = st.text_input("Ask a question about your PDF:")

        if st.button("Get Answer"):
            if question.strip():
                with st.spinner("Finding your answer..."):
                    response = client.models.generate_content(
                        model=MODEL,
                        contents=f"""
                        Answer the question using only the PDF content below.
                        If the answer is not in the PDF, say:
                        "This information is not available in the uploaded PDF."

                        PDF CONTENT:
                        {pdf_text[:20000]}

                        QUESTION:
                        {question}
                        """
                    )

                st.subheader("Answer")
                st.write(response.text)