import os
import streamlit as st
from resume_processor import load_resume , analyze_resume , store_to_vectordb, query_db

st.set_page_config(page_title = "Ai resume analyzer" , page_icon = ":briefcase")
st.title("AI resume analyzer")
st.markdown("Upload your resume and job description to get a detailed analysis of how well your resume matches")

job_desc= st.text_area("paste job description in not more than 300 words ::", height=200)

uploaded_Resume = st.file_uploader("Upload your resume pdf or docx::", type =["pdf" , "docx"])

if st.button("Analyze and store") and uploaded_Resume and job_desc:
    with open(uploaded_Resume.name , "wb") as f:
        f.write(uploaded_Resume.getbuffer())
    
    with st.spinner("Analyzing resume..."):
        docs = load_resume(uploaded_Resume.name)
        report = analyze_resume(docs , job_desc)
        store_to_vectordb(docs)
        st.success("Resume analyzed and stored successfully")
        st.subheader("AI Resume summary")
        st.write(report)
        st.download_button("Download report" , report , file_name = "report _analysis_report.txt")

st.divider()
st.subheader("Query your resume data")
query =  st.text_input("Enter your query about resume data")

if st.button("Search Resume") and query:
    with st.spinner("Searching .."):
        result = query_db(query)
    if result:
            st.markdown(f"** result :**")
            st.write(result.strip())
    else:
        st.warning("No Relevant information found")

