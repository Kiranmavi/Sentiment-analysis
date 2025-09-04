import os
import streamlit as st
from transformers import pipeline
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
import pytesseract
from langchain_community.document_loaders import PyPDFLoader
import fitz 
import re
import pandas as pd

# import nltk.data

# original_load = nltk.data.load

def patched_load(resource):
    if resource == "tokenizers/punkt_tab/english":
        return original_load("tokenizers/punkt/english")
    return original_load(resource)

# nltk.data.load = patched_load

DATA_DIR = "data"
DB_DIR = "db"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)
check_rag=False

st.title("📄 PDF Q&A with Hugging Face")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
query = st.text_input("Ask a question about the PDF")

def load_qa_pipeline():
    # for qa answering
        # pipe = pipeline("text2text-generation", model="google/flan-t5-base", max_length=512)

        # return HuggingFacePipeline(pipeline=pipe)
    
    # for sentiment analysis
    return pipeline("text-classification", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")

llm = load_qa_pipeline()

def split_into_sentences(text):
     return [s.strip() for s in re.split(r'(?<=[.!?])\s+|-\s+', text) if s.strip()]

if uploaded_file:
    pdf_path = os.path.join(DATA_DIR, uploaded_file.name)
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.read())

    with st.spinner("Extracting and chunking..."):
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()

        # splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        # chunks = splitter.split_documents(docs)

        # embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        # vectorstore = FAISS.from_documents(chunks, embeddings)
        # vectorstore.save_local(DB_DIR)
        cleaned_docs = [doc.page_content.replace('\n', ' ') for doc in docs]
        combined_docs=" ".join(cleaned_docs)

        sentence_array = split_into_sentences(combined_docs)
        main_activity = sentence_array[0]
        final_status=''
        # for option 1
        sentiment_data = []
 
        # for option 2
        header_sentences = sentence_array[1:]
        status_row=[]

        st.write(sentence_array)
        st.write(combined_docs)
        
        st.success("✅ PDF processed and stored!")

        if len(sentence_array) >= 1:
            st.subheader("📊 Sentiment Analysis for Each Sentence")
            for i, sentence in enumerate(sentence_array[1:], start=1): 
                result = llm(sentence)[0]
                st.write(result)
                label = result["label"]
                score = result["score"]
                if label.lower() == "positive":
                    st.warning(f"Sentence {i}: {label} (Confidence: {score:.2f})")
                    final_status = 'Warning'

                elif label.lower() == "negative":
                    st.error(f"Sentence {i}: {label} (Confidence: {score:.2f})")
                    final_status='Error'

                else:
                    st.info(f"Sentence {i}: {label} (Confidence: {score:.2f})")

                st.markdown(f"""
                **Sentence:** {sentence}  
                ➤ **Sentiment:** {label}  
                ➤ **Confidence:** {score:.2f}
                """)
                status_row.append(final_status)
                 # Store for CSV
                sentiment_data.append({
                    "Sub Activity": sentence,
                    "Status": final_status,
                })

                

    # Create CSV with Main Activity and sentiment data
        if sentiment_data:

            # option 1
            df = pd.DataFrame(sentiment_data)
            df.insert(0, "Main Activity", main_activity)  # Insert title as a column

            # option 2 
            columns = ["Main Activity"] + header_sentences
            data1 = [[main_activity] + status_row]
            df1 = pd.DataFrame(data1, columns=columns)

            st.download_button(
                label="📥 Download CSV option 1",
                data=df.to_csv(index=False).encode('utf-8'),
                file_name="sentiment_analysis1.csv",
                mime="text/csv"
            )

            st.download_button(
                label="📥 Download CSV option 2",
                data=df1.to_csv(index=False).encode('utf-8'),
                file_name="sentiment_analysis2.csv",
                mime="text/csv"
            )

        else:
            st.warning("No sentences found.")
    
    st.success("✅ Analysis complete!")
    

# Run QA
if query and os.path.exists(DB_DIR) and check_rag:
    with st.spinner("Searching and answering..."):
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = FAISS.load_local(DB_DIR, embeddings, allow_dangerous_deserialization=True)

        retriever = vectorstore.as_retriever()

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            return_source_documents=True
        )

        result = qa_chain.run(query)
        st.markdown("### ✅ Answer:")
        st.write(result)

        with st.expander("📚 Source chunks"):
            for i, doc in enumerate(qa_chain.retriever.get_relevant_documents(query)):
                st.markdown(f"**Chunk {i+1}:**")
                st.write(doc.page_content)
