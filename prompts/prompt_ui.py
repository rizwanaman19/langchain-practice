from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, load_prompt
import streamlit as st

model = ChatOllama(model= "llama3.2:3b")

st.header("Research Tool")

paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 

length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )



if st.button('summarize'):
    result = model.invoke(user_input)
    st.write(result.content)