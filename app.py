import streamlit as st
from rag import answer_question

st.set_page_config(
    page_title="Campus AI Assistant",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Campus AI Assistant")
st.caption("Ask questions about university registration, IT services, student card, library, and international student support.")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! I can answer questions based on the university knowledge base. What would you like to know?"
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about the university...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the university knowledge base..."):
            answer, sources = answer_question(question)

            source_text = "\n\n**Sources:**\n" + "\n".join([f"- {s}" for s in sources])
            final_answer = answer + source_text

            st.markdown(final_answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": final_answer
    })