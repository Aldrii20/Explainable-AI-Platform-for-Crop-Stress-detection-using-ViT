# faq.py

import streamlit as st
import json
import difflib
import os

def faq_page():
    st.title("❓ FAQ Chatbot")
    st.write("Type your question below. The bot handles typos and context-aware follow-ups.")

    def load_faq_data(path="bot.json"):
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    faq_data = load_faq_data()

    if "faq_history" not in st.session_state:
        st.session_state.faq_history = []
    if "clear_input" not in st.session_state:
        st.session_state.clear_input = False

    for entry in st.session_state.faq_history:
        role = "You" if entry["role"] == "user" else "Bot"
        st.markdown(f"**{role}:** {entry['content']}")

    def find_answer(query):
        q = query.lower().strip()
        questions = [e['question'].lower() for e in faq_data]
        if q in questions:
            return faq_data[questions.index(q)]['answer']
        close = difflib.get_close_matches(q, questions, n=1, cutoff=0.6)
        if close:
            return faq_data[questions.index(close[0])]['answer']
        for i, ques in enumerate(questions):
            if q in ques:
                return faq_data[i]['answer']
        return None

    user_query = st.text_input("You:", key="faq_input", value="" if st.session_state.clear_input else "")
    if st.button("Send", key="faq_send") and user_query:
        st.session_state.clear_input = True
        st.session_state.faq_history.append({"role": "user", "content": user_query})
        ans = find_answer(user_query)
        reply = ans if ans else "Sorry, I couldn't find an answer."
        st.session_state.faq_history.append({"role": "assistant", "content": reply})
    else:
        st.session_state.clear_input = False
