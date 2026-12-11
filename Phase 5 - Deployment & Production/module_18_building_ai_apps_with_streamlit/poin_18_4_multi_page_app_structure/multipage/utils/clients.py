# utils/clients.py
import os

import anthropic
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI


@st.cache_resource
def get_anthropic_client() -> anthropic.Anthropic:
    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY") or st.secrets["ANTHROPIC_API_KEY"]
    return anthropic.Anthropic(api_key=api_key, base_url="https://api.llmsrelay.com")


@st.cache_resource
def get_openai_client() -> OpenAI:
    return OpenAI(api_key=st.secrets["OPENAI_API_KEY"])
