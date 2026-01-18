import streamlit as st
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_deepseek import ChatDeepSeek
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()


@st.cache_resource
def load_faiss_db(persist_directory="./faiss_db", embedding_model="all-MiniLM-L6-v2"):
    """Load FAISS vector database from disk (cached for performance)"""
    if not os.path.exists(persist_directory):
        st.error(f"❌ FAISS database not found at {persist_directory}. Please run ingestion_pipeline.py first to create the database.")
        st.stop()
    
    # Load embeddings (must match the model used during ingestion)
    embedding = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    # Load FAISS vector database from disk
    db = FAISS.load_local(
        persist_directory,
        embedding,
        allow_dangerous_deserialization=True
    )
    
    return db


def create_retriever(db, k=5, search_type="similarity"):
    """Create a retriever from FAISS database"""
    if search_type == "mmr":
        retriever = db.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": k * 2}
        )
    else:
        retriever = db.as_retriever(search_kwargs={"k": k})
    
    return retriever


@st.cache_resource
def load_llm():
    """Load DeepSeek LLM (cached for performance)"""
    return ChatDeepSeek(
        model="deepseek-chat",
        temperature=0.1,  # Lower temperature for more focused answers
        max_tokens=2000
    )


def create_rag_chain(retriever, llm):
    """Create a RAG chain that combines retrieval and generation"""
    # System prompt for clear and helpful responses
    system_prompt = """You are a helpful assistant that answers questions based on the provided context documents.
    
Your task is to:
1. Analyze the retrieved documents carefully
2. Extract relevant information that answers the user's question
3. Provide a clear, concise, and well-structured answer
4. If the information is not in the context, say so clearly
5. Format your response in a readable way with bullet points or paragraphs as appropriate

Context documents:
{context}

Question: {input}

Answer based on the context above:"""
    
    # Create prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}")
    ])
    
    # Create document chain
    document_chain = create_stuff_documents_chain(llm, prompt)
    
    # Create retrieval chain
    rag_chain = create_retrieval_chain(retriever, document_chain)
    
    return rag_chain


# Page configuration
st.set_page_config(
    page_title="RAG Query System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("🔍 RAG Query System")
st.markdown("Query your document database using semantic search powered by FAISS and HuggingFace embeddings.")

# Sidebar for configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Search parameters
    num_results = st.slider("Number of results", min_value=1, max_value=20, value=10, step=1)
    search_type = st.selectbox(
        "Search type",
        ["similarity", "mmr"],
        help="Similarity: Returns most similar documents. MMR: Returns diverse results."
    )
    
    st.divider()
    
    # Database info
    st.subheader("📊 Database Info")
    persist_directory = "./faiss_db"
    if os.path.exists(persist_directory):
        st.success("✅ FAISS database loaded")
        # Count files in directory
        files = os.listdir(persist_directory)
        st.info(f"Database location: `{persist_directory}`")
    else:
        st.error("❌ Database not found")
    
    st.divider()
    
    # LLM Configuration
    st.subheader("🤖 LLM Settings")
    use_llm = st.checkbox("Use DeepSeek LLM for answers", value=True, help="Generate AI-powered answers from retrieved documents")
    
    if use_llm:
        st.info("💡 Make sure DEEPSEEK_API_KEY is set in .env file")
    
    st.divider()
    
    # About section
    st.subheader("ℹ️ About")
    st.markdown("""
    This RAG (Retrieval-Augmented Generation) system uses:
    - **FAISS** for fast similarity search
    - **HuggingFace Embeddings** (all-MiniLM-L6-v2)
    - **DeepSeek LLM** for generating clear answers
    - **Free & Local** - Embeddings run locally
    """)

# Load FAISS database
try:
    with st.spinner("Loading FAISS database..."):
        db = load_faiss_db()
    st.success("✅ Database loaded successfully!")
except Exception as e:
    st.error(f"Error loading database: {str(e)}")
    st.stop()

# Initialize session state
if 'llm_loaded' not in st.session_state:
    st.session_state.llm_loaded = False
if 'rag_chain' not in st.session_state:
    st.session_state.rag_chain = None

# Create retriever (will be recreated when parameters change)
retriever = create_retriever(db, k=num_results, search_type=search_type)

# Load LLM if enabled
if use_llm and not st.session_state.llm_loaded:
    try:
        with st.spinner("Loading DeepSeek LLM..."):
            llm = load_llm()
            st.session_state.rag_chain = create_rag_chain(retriever, llm)
            st.session_state.llm_loaded = True
        st.success("✅ LLM loaded successfully!")
    except Exception as e:
        st.error(f"❌ Error loading LLM: {str(e)}")
        st.info("💡 Make sure DEEPSEEK_API_KEY is set in your .env file")
        use_llm = False
elif use_llm and st.session_state.llm_loaded:
    # Recreate chain if retriever parameters changed
    if st.session_state.rag_chain is None:
        llm = load_llm()
        st.session_state.rag_chain = create_rag_chain(retriever, llm)

# Main query interface
st.divider()
st.subheader("💬 Ask a Question")

# Query input
query = st.text_input(
    "Enter your query:",
    placeholder="e.g., What skills are mentioned? What is the experience level?",
    label_visibility="collapsed"
)

# Example queries
st.markdown("**Example queries:**")
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("What skills are mentioned?", use_container_width=True):
        query = "What skills are mentioned?"
with col2:
    if st.button("What is the experience level?", use_container_width=True):
        query = "What is the experience level?"
with col3:
    if st.button("What companies are mentioned?", use_container_width=True):
        query = "What companies are mentioned?"

# Process query
if query:
    if use_llm and st.session_state.rag_chain:
        # Use RAG chain with LLM for generated answer
        with st.spinner("🤖 Generating answer with DeepSeek LLM..."):
            try:
                result = st.session_state.rag_chain.invoke({"input": query})
                
                # Display generated answer prominently
                st.divider()
                st.subheader("🤖 AI-Generated Answer")
                st.info(result['answer'])
                
                # Display source documents
                if 'context' in result and result['context']:
                    st.divider()
                    st.subheader(f"📄 Source Documents ({len(result['context'])} documents used)")
                    
                    for i, doc in enumerate(result['context'], 1):
                        with st.expander(f"📄 Source Document {i}", expanded=(i == 1)):
                            st.markdown("**Content:**")
                            st.markdown(doc.page_content)
                            
                            if hasattr(doc, 'metadata') and doc.metadata:
                                st.markdown("**Metadata:**")
                                st.json(doc.metadata)
                    
                    # Summary statistics
                    with st.expander("📊 Summary", expanded=False):
                        st.metric("Source Documents", len(result['context']))
                        avg_length = sum(len(doc.page_content) for doc in result['context']) / len(result['context'])
                        st.metric("Average Content Length", f"{int(avg_length)} characters")
                        
            except Exception as e:
                st.error(f"Error generating answer: {str(e)}")
                st.exception(e)
                st.info("Falling back to raw retrieval...")
                use_llm = False
    
    if not use_llm or not st.session_state.rag_chain:
        # Fallback to raw retrieval
        with st.spinner("Searching..."):
            try:
                results = retriever.invoke(query)
                
                # Display results
                st.divider()
                st.subheader(f"📄 Results ({len(results)} documents found)")
                
                if len(results) == 0:
                    st.warning("No results found. Try a different query.")
                else:
                    # Display each result
                    for i, doc in enumerate(results, 1):
                        with st.expander(f"📄 Document {i}", expanded=(i == 1)):
                            # Content
                            st.markdown("**Content:**")
                            st.markdown(doc.page_content)
                            
                            # Metadata
                            if hasattr(doc, 'metadata') and doc.metadata:
                                st.markdown("**Metadata:**")
                                st.json(doc.metadata)
                            
                            st.divider()
                    
                    # Summary statistics
                    with st.expander("📊 Summary", expanded=False):
                        st.metric("Total Results", len(results))
                        avg_length = sum(len(doc.page_content) for doc in results) / len(results)
                        st.metric("Average Content Length", f"{int(avg_length)} characters")
                        
            except Exception as e:
                st.error(f"Error processing query: {str(e)}")
                st.exception(e)

# Footer
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        <p>Powered by FAISS • HuggingFace • DeepSeek LLM • Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)
