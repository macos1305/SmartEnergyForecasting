import streamlit as st

from components.sidebar import sidebar
from components.header import header
from components.about import about_page

st.set_page_config(
    page_title="About",
    page_icon="ℹ️",
    layout="wide"
)

sidebar()

header()

about_page()