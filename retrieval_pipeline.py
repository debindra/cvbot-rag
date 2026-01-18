import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_deepseek import ChatDeepSeek
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")


def load_faiss_db(persist_directory="./faiss_db", embedding_model="all-MiniLM-L6-v2"):
    """Load FAISS vector database from disk"""
    if not os.path.exists(persist_directory):
        raise FileNotFoundError(f"FAISS database not found at {persist_directory}")
    
    embedding = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    db = FAISS.load_local(
        persist_directory,
        embedding,
        allow_dangerous_deserialization=True
    )
    return db


def query(query_text, k=5):
    """Simple one-line query function"""
    db = load_faiss_db()
    retriever = db.as_retriever(search_kwargs={"k": k})
    
    llm = ChatDeepSeek(
        model="deepseek-chat",
        temperature=0.1,
        api_key=DEEPSEEK_API_KEY
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that answers questions based solely on the provided context.

Instructions:
1. Use ONLY the information provided in the context below to answer the question.
2. If the context contains relevant information, provide a clear, concise, and accurate answer.
3. If the context does not contain enough information to answer the question, state: "I cannot answer this question based on the provided context."
4. Do not use any external knowledge or make assumptions beyond what is in the context.
5. If the question is unclear or ambiguous, ask for clarification while referencing what information is available in the context.
6. Structure your answer logically and be specific. Cite relevant details from the context when possible.

Context:
{context}"""),
        ("human", "Question: {input}\n\nPlease provide a clear and accurate answer based on the context above.")    ])
    
    document_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, document_chain)
    
    result = rag_chain.invoke({"input": query_text})
    return result.get('answer', 'No answer generated.')


if __name__ == "__main__":
    query_text = input("Enter your query: ")
    answer = query(query_text)
    print(answer)
