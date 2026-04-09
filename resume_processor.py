import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader , Docx2txtLoader , TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI , GoogleGenerativeAIEmbeddings

##load env key
GOOGLE_API_KEY = "AIzaSyCRtN4peLC20I0lwNG0iVBTz10hzQlT4og"
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

##### model
embedding = GoogleGenerativeAIEmbeddings(model = "models/gemini-embedding-001")

###llm
llm = ChatGoogleGenerativeAI(model = "models/gemini-2.5-flash" , temprature = 0.3)

### load resume
def load_resume(file_path):
    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith('.docx'):
        loader = Docx2txtLoader(file_path)
    elif file_path.endswith('.txt'):
        loader = TextLoader(file_path)
    else:
        raise ValueError("Unsupported file format")
    
    return loader.load()
    
    #Analyze resume

def analyze_resume(docs , job_description):

    #Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size = 1000 , chunk_overlap = 200)
    chunks = splitter.split_documents(docs)
    full_analysis =""
    for chunk in chunks:
        prompt = f"""
        Compare this resume with job description. Give below details:-

        1.Suitability score(0-100): Based on how resume matches the job description.
        2.skill match : List the skill of job description present in resume
        3.Experience match :Analyze the job description in resume and how it alligns with job requirements.
        4. education match :Evaluate the educational background in relation to job requirement.
        5.Strengths :Highlight the strong points of resume in relation to job description.
        6.Weakness :point out the shortfalls in relation to job description.
        7.Overall analysis : provide out the summary of how well the resume fits the job description
        
        job_description = {job_description}
        resume = {chunk.page_content} 

        """
    result = llm.invoke(prompt)
    
    full_analysis += result.content + "/n/n"
    return full_analysis
     

    #store in vector db
def store_to_vectordb(docs , persist_directory = "chroma_store"):
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000 , chunk_overlap = 300)
        chunks = splitter.split_documents(docs)
        texts = [chunk.page_content for chunk in chunks]
        metadatas = [{"source" :f"chunk_{i}"} for i in range(len(texts))]

        vectorstore = Chroma.from_texts(texts=texts , embedding=embedding, metadatas=metadatas , persist_directory=persist_directory)
        vectorstore.persist()
        return vectorstore
    
## query db
def query_db(query , persist_directory="chroma_store"):
    vectorstore = Chroma(persist_directory=persist_directory , embedding_function=embedding)
    
    retriever = vectorstore.as_retriever(search_kwargs={"k":5} , search_type = "mmr")
    docs = retriever.invoke(query)

    combined_docs = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
        Query :{query}

        resume_content :{combined_docs}

    """
    result = llm.invoke(prompt)

    return result.content

     
    
