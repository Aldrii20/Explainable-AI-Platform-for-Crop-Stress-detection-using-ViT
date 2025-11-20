# home.py

import streamlit as st

# Safe import plant feature
try:
    from plant import plant_page
    PLANT_AVAILABLE = True
except ImportError:
    PLANT_AVAILABLE = False

# Safe import satellite feature
try:
    from satellite import satellite_page
    SATELLITE_AVAILABLE = True
except ImportError:
    SATELLITE_AVAILABLE = False

# Safe import FAQ feature
try:
    from faq import faq_page
    FAQ_AVAILABLE = True
except ImportError:
    FAQ_AVAILABLE = False

st.set_page_config(page_title="GeoVision", layout="wide")

st.title("🌱 Introducing GeoVision")
st.write(
    """
GeoVision helps you analyze plant health and crop fields. 
Click a button below to start analyzing.
"""
)

if 'page' not in st.session_state:
    st.session_state.page = "home"

col1, col2, col3 = st.columns(3)
with col1:
    if st.button("🌱 Analyze Plant Disease"):
        st.session_state.page = "plant"
with col2:
    if st.button("🚜 Analyze Satellite Imagery"):
        st.session_state.page = "satellite"
with col3:
    if st.button("❓ FAQ"):
        st.session_state.page = "faq"

if st.session_state.page == "home":
    st.write("Click a button above to start analyzing plants or crops.")

elif st.session_state.page == "plant":
    if PLANT_AVAILABLE:
        plant_page()
    else:
        st.warning("Analyze Plant Disease feature is coming soon!")

elif st.session_state.page == "satellite":
    if SATELLITE_AVAILABLE:
        satellite_page()
    else:
        st.warning("Analyze Satellite Imagery feature is coming soon!")

elif st.session_state.page == "faq":
    if FAQ_AVAILABLE:
        faq_page()
    else:
        st.warning("FAQ feature is coming soon!")
