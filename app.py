from dotenv import load_dotenv
import streamlit as st
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
import logging
import os
import time
from datetime import datetime
from typing import Optional, Dict, Any
import json

from langchain.schema import Document
from prompts import SYSTEM_PROMPT, WELCOME_MESSAGE
from assistant import Assistant
from gui import AssistantGUI
from rag_cache import RAGCache

# Load environment variables
load_dotenv()

# ============ ENHANCED CONFIG ============
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("LLM_MODEL", "phi")  # Local models: phi, mistral, neural-chat
PERSIST_DIR = os.getenv("PERSIST_DIR", "./chroma_index")

# Retrieval configuration - optimized for local models
DEFAULT_K = int(os.getenv("DEFAULT_K", "3"))  # Reduced from 5
DEFAULT_SEARCH_TYPE = os.getenv("SEARCH_TYPE", "similarity")  # similarity for local models

# ============ LOGGING SETUP ============
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    level=logging.INFO
)

# ============ STREAMLIT CONFIG ============
st.set_page_config(
    page_title="Technical Support Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UX
st.markdown("""
    <style>
    .stAlert {border-radius: 10px;}
    .metric-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        margin: 5px 0;
    }
    </style>
""", unsafe_allow_html=True)


# ============ CACHING & INITIALIZATION ============

@st.cache_resource(ttl=3600, show_spinner="🔄 Loading Vector Store...")
def init_vector_store() -> Optional[Chroma]:
    """Initialize and cache the vector store with health checks."""
    try:
        logger.info(f"Initializing vector store: model={EMBED_MODEL}, path={PERSIST_DIR}")
        
        # Verify persist directory exists
        if not os.path.exists(PERSIST_DIR):
            logger.error(f"Persist directory not found: {PERSIST_DIR}")
            st.error(f"⚠️ Index directory not found: {PERSIST_DIR}")
            st.info("💡 Please run `create_index_chroma.py` first to generate the index.")
            return None
        
        embedding_function = OllamaEmbeddings(model=EMBED_MODEL)
        
        # Test embedding connection
        try:
            test_embed = embedding_function.embed_query("test")
            logger.info(f"Embedding test successful. Dimension: {len(test_embed)}")
        except Exception as e:
            logger.error(f"Embedding service not responding: {e}")
            st.error("⚠️ Embedding service (Ollama) is not running. Please start it first.")
            return None

        vectorstore = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embedding_function,
            collection_name="optimized_rag_collection",
        )

        # expose embedding function for other parts of the app and cached wrappers
        try:
            st.session_state.embedding_function = embedding_function
        except Exception:
            pass
        
        # Verify vectorstore has documents
        try:
            collection = vectorstore._collection
            doc_count = collection.count()
            logger.info(f"Vector store loaded successfully. Documents: {doc_count}")
            
            if doc_count == 0:
                st.warning("⚠️ Vector store is empty. Please index some documents first.")
                return None
                
        except Exception as e:
            logger.warning(f"Could not verify document count: {e}")

        return vectorstore
        
    except Exception as e:
        logger.error(f"Error initializing vector store: {str(e)}", exc_info=True)
        st.error(f"⚠️ Failed to initialize vector store: {str(e)}")
        return None


@st.cache_resource(show_spinner="🤖 Loading LLM...")
def init_llm(model_name: str = LLM_MODEL) -> Optional[OllamaLLM]:
    """Initialize and cache the LLM with optimized parameters for local models."""
    try:
        logger.info(f"Loading LLM model: {model_name}")

        # Optimized parameters for local models
        llm = OllamaLLM(
            model=model_name,
            temperature=0.3,  # Lower for consistency (was 0.7)
            top_p=0.8,  # Better quality responses
            num_predict=256,  # Limit tokens for faster response
        )

        # Health check
        try:
            test_response = llm.invoke("Hi")
            logger.info(f"LLM health check passed. Response length: {len(test_response)}")
        except Exception as e:
            logger.error(f"LLM not responding: {e}")
            st.error("⚠️ LLM service (Ollama) is not running or model not available.")
            st.info(f"💡 Please ensure Ollama is running and model '{model_name}' is installed.")
            return None

        return llm

    except Exception as e:
        logger.error(f"Error initializing LLM: {e}", exc_info=True)
        st.error(f"⚠️ Failed to initialize LLM: {e}")
        return None


@st.cache_resource(show_spinner="Building keyword index...")
def _build_bm25_retriever(persist_dir: str, k: int):
    """Build a BM25 retriever from all documents stored in Chroma. Returns None on failure."""
    try:
        from langchain_community.retrievers import BM25Retriever

        raw = init_vector_store().get()
        texts = raw.get("documents") or []
        metas = raw.get("metadatas") or [{}] * len(texts)

        docs = [
            Document(page_content=t, metadata=m or {})
            for t, m in zip(texts, metas)
            if t and len(t.strip()) > 30
        ]
        if not docs:
            return None

        bm25 = BM25Retriever.from_documents(docs, k=k)
        logger.info(f"BM25 index built from {len(docs)} documents")
        return bm25

    except ImportError:
        logger.warning("rank_bm25 not installed — semantic-only. Install with: pip install rank_bm25")
        return None
    except Exception as e:
        logger.warning(f"Could not build BM25 retriever: {e}")
        return None


def create_retriever(vector_store: Chroma, k: int, search_type: str, use_compression: bool = False):
    """Create a retriever optimized for local models (no compression)."""
    search_kwargs = {"k": k}

    # Use similarity search for local models (faster than MMR)
    semantic_retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs=search_kwargs
    )

    try:
        from langchain.retrievers import EnsembleRetriever
        bm25 = _build_bm25_retriever(PERSIST_DIR, k)
        if bm25:
            retriever = EnsembleRetriever(
                retrievers=[bm25, semantic_retriever],
                weights=[0.35, 0.65],
            )
            logger.info("Using hybrid BM25 + semantic retriever")
        else:
            retriever = semantic_retriever
    except Exception as e:
        logger.warning(f"Hybrid retriever unavailable: {e}")
        retriever = semantic_retriever

    # Compression disabled for local models (too slow)
    return retriever


@st.cache_data(ttl=3600)
def cached_embed_query(query: str):
    """Cached wrapper around embedding queries using the app embedding function.
    Falls back gracefully if embedding function is not available.
    """
    ef = st.session_state.get("embedding_function", None)
    if not ef:
        raise RuntimeError("Embedding function not available in session_state")
    return ef.embed_query(query)


# ============ SESSION STATE MANAGEMENT ============

def init_session_state():
    """Initialize all session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "ai", "content": WELCOME_MESSAGE}]
    
    if "metrics" not in st.session_state:
        st.session_state.metrics = {
            "total_queries": 0,
            "total_tokens": 0,
            "avg_response_time": 0,
            "session_start": datetime.now()
        }
    
    if "retrieval_config" not in st.session_state:
        st.session_state.retrieval_config = {
            "k": DEFAULT_K,
            "search_type": DEFAULT_SEARCH_TYPE,
            "use_compression": False
        }


def update_metrics(response_time: float, token_count: int = 0):
    """Update session metrics."""
    metrics = st.session_state.metrics
    metrics["total_queries"] += 1
    metrics["total_tokens"] += token_count
    
    # Update rolling average
    n = metrics["total_queries"]
    current_avg = metrics["avg_response_time"]
    metrics["avg_response_time"] = (current_avg * (n - 1) + response_time) / n


def export_conversation():
    """Export conversation history to JSON."""
    export_data = {
        "messages": st.session_state.messages,
        "metrics": st.session_state.metrics,
        "config": {
            "embed_model": EMBED_MODEL,
            "llm_model": LLM_MODEL,
            "retrieval": st.session_state.retrieval_config
        },
        "exported_at": datetime.now().isoformat()
    }
    return json.dumps(export_data, indent=2)


# ============ SIDEBAR CONFIGURATION ============

def render_sidebar(vector_store: Chroma):
    """Render enhanced sidebar with controls and metrics."""
    
    st.sidebar.title("Configuration")
    
    # Status indicators
    st.sidebar.subheader("System Status")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.metric("Vector Store", "Online" if vector_store else "Offline")
    with col2:
        st.metric("LLM", "Ready")
    
    # Document count
    try:
        doc_count = vector_store._collection.count()
        st.sidebar.metric("Indexed Docs", f"{doc_count:,}")
    except:
        pass
    
    st.sidebar.divider()
    
    # Retrieval settings
    st.sidebar.subheader("🔍 Retrieval Settings")

    k = st.sidebar.slider(
        "Documents to retrieve (k)",
        min_value=1,
        max_value=5,  # Reduced max from 10
        value=st.session_state.retrieval_config["k"],
        help="Number of relevant documents to retrieve"
    )

    search_type = st.sidebar.selectbox(
        "Search strategy",
        options=["similarity"],  # Only similarity for local models
        index=0,
        help="Optimized for local models"
    )

    # Compression disabled for local models
    use_compression = False
    
    # Update config if k changed
    if k != st.session_state.retrieval_config["k"]:
        st.session_state.retrieval_config = {
            "k": k,
            "search_type": "similarity",
            "use_compression": False
        }
        st.sidebar.success("Settings updated!")
    
    st.sidebar.divider()
    
    # Session metrics
    st.sidebar.subheader("Session Metrics")
    metrics = st.session_state.metrics
    
    st.sidebar.metric("Total Queries", metrics["total_queries"])
    st.sidebar.metric("Avg Response Time", f"{metrics['avg_response_time']:.2f}s")
    
    session_duration = datetime.now() - metrics["session_start"]
    st.sidebar.metric("Session Duration", f"{session_duration.seconds // 60}m")
    
    st.sidebar.divider()
    
    # Actions
    st.sidebar.subheader("Actions")
    
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        if st.button("🧹 Clear Chat", use_container_width=True):
            st.session_state.messages = [{"role": "ai", "content": WELCOME_MESSAGE}]
            st.rerun()
    
    with col2:
        if st.button("Reset Metrics", use_container_width=True):
            st.session_state.metrics = {
                "total_queries": 0,
                "total_tokens": 0,
                "avg_response_time": 0,
                "session_start": datetime.now()
            }
            st.rerun()
    
    # Export conversation
    if st.sidebar.button("Export Conversation", use_container_width=True):
        export_json = export_conversation()
        st.sidebar.download_button(
            label="💾 Download JSON",
            data=export_json,
            file_name=f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True
        )

    # Cache controls (only shown if a cache instance is attached in session_state)
    st.sidebar.divider()
    st.sidebar.subheader("🗄️ Cache")
    cache_obj = st.session_state.get("rag_cache", None)
    if cache_obj:
        stats = cache_obj.get_cache_stats()
        st.sidebar.metric("Embeddings", stats.get("embedding_size", 0))
        st.sidebar.metric("Retrievals", stats.get("retrieval_size", 0))
        st.sidebar.metric("Responses", stats.get("response_size", 0))

        col1, col2 = st.sidebar.columns(2)
        with col1:
            if st.button("Clear Cache", use_container_width=True):
                cache_obj.clear_cache("all")
                st.sidebar.success("Cache cleared")
        with col2:
            if st.button("Save Cache", use_container_width=True):
                cache_obj.save_to_disk()
                st.sidebar.success("Cache saved to disk")


# ============ MAIN APPLICATION ============

def main():
    """Main application entry point."""
    
    # Initialize session state
    init_session_state()
    
    # Initialize vector store
    vector_store = init_vector_store()
    if vector_store is None:
        st.error("Cannot start application without vector store.")
        st.stop()
    
    # Initialize LLM
    llm = init_llm()
    if llm is None:
        st.error("Cannot start application without LLM.")
        st.stop()
    
    # Initialize cache and render sidebar
    if "rag_cache" not in st.session_state:
        st.session_state.rag_cache = RAGCache(cache_dir="./cache", ttl_seconds=60*60*24, max_entries=1000)

    render_sidebar(vector_store)
    
    # Create optimized retriever
    retriever = create_retriever(
        vector_store,
        k=st.session_state.retrieval_config["k"],
        search_type=st.session_state.retrieval_config["search_type"],
        use_compression=st.session_state.retrieval_config["use_compression"]
    )
    
    # Initialize assistant with timing
    start_time = time.time()
    
    assistant = Assistant(
        system_prompt=SYSTEM_PROMPT,
        llm=llm,
        message_history=st.session_state.messages,
        vector_store=vector_store,
        retriever=retriever,
        enable_query_expansion=False,  # Disabled for local models
        enable_validation=False,  # Disabled for local models
    )
    # Attach cache to assistant for runtime caching
    try:
        assistant.attach_cache(st.session_state.rag_cache)
    except Exception:
        pass
    
    init_time = time.time() - start_time
    logger.info(f"Assistant initialized in {init_time:.2f}s")
    
    # Initialize and render GUI
    gui = AssistantGUI(assistant)
    
    # Wrap GUI render with performance tracking
    query_start = time.time()
    gui.render()
    
    # Update metrics if there's a new query
    if len(st.session_state.messages) > 1:  # More than just welcome message
        query_time = time.time() - query_start
        if query_time > 0.1:  # Only track actual queries
            update_metrics(query_time)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Application error: {e}", exc_info=True)
        st.error(f"Application error: {e}")
        st.info("Please check the logs and restart the application.")