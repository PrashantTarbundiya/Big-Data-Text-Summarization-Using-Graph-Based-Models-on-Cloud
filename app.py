import streamlit as st
import numpy as np
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import re

# ---------------------------------------------------------
# Core Algorithm Functions (From Notebook 1)
# ---------------------------------------------------------

def preprocess_text(text):
    """Split text into sentences and clean"""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    return sentences

def build_similarity_matrix(sentences):
    """Build TF-IDF cosine similarity matrix"""
    # Create vectorizer
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(sentences)
    return cosine_similarity(tfidf_matrix)

def textrank_summarize(sentences, similarity_matrix, num_sentences=3):
    """TextRank: PageRank-based sentence ranking"""
    nx_graph = nx.from_numpy_array(similarity_matrix)
    scores = nx.pagerank(nx_graph, alpha=0.85, max_iter=100)
    ranked = sorted(((scores[i], i, s) for i, s in enumerate(sentences)), reverse=True)
    top_indices = sorted([idx for _, idx, _ in ranked[:num_sentences]])
    return ' '.join([sentences[i] for i in top_indices])

def lexrank_summarize(sentences, similarity_matrix, num_sentences=3, threshold=0.1):
    """LexRank: Eigenvector centrality-based ranking"""
    lex_matrix = np.copy(similarity_matrix)
    lex_matrix[lex_matrix < threshold] = 0
    nx_graph = nx.from_numpy_array(lex_matrix)
    try:
        scores = nx.eigenvector_centrality_numpy(nx_graph)
    except:
        scores = nx.degree_centrality(nx_graph)
    ranked = sorted(((scores[i], i, s) for i, s in enumerate(sentences)), reverse=True)
    top_indices = sorted([idx for _, idx, _ in ranked[:num_sentences]])
    return ' '.join([sentences[i] for i in top_indices])

def hits_summarize(sentences, similarity_matrix, num_sentences=3):
    """HITS: Hub and Authority based ranking"""
    nx_graph = nx.from_numpy_array(similarity_matrix, create_using=nx.DiGraph)
    hubs, authorities = nx.hits(nx_graph, max_iter=100)
    
    # Use authority scores for sentence importance
    ranked = sorted(((authorities[i], i, s) for i, s in enumerate(sentences)), reverse=True)
    top_indices = sorted([idx for _, idx, _ in ranked[:num_sentences]])
    return ' '.join([sentences[i] for i in top_indices])

# ---------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------

st.set_page_config(page_title="Graph-Based Text Summarizer", page_icon="📝", layout="wide")

st.title("📝 Graph-Based Text Summarizer")
st.markdown("This app implements **TextRank**, **LexRank**, and **HITS** summarization algorithms using `NetworkX`.")

# Main Input Section
with st.sidebar:
    st.header("Settings")
    algorithm = st.selectbox("Select Algorithm", ["TextRank", "LexRank", "HITS"])
    num_sentences = st.slider("Number of Sentences", min_value=1, max_value=10, value=3)
    
    st.markdown("---")
    st.markdown("Algorithms based on Graph Centrality:")
    st.markdown("- **TextRank:** PageRank on sentences")
    st.markdown("- **LexRank:** Eigenvector centrality")
    st.markdown("- **HITS:** Authorities & Hubs")

# Text Area for input
source_text = st.text_area("Paste your article or text here:", height=300, 
                           placeholder="Artificial intelligence and machine learning have transformed the landscape of modern technology...")

if st.button("Summarize", type="primary"):
    if not source_text.strip():
        st.warning("Please enter some text to summarize.")
    else:
        with st.spinner(f"Running {algorithm}..."):
            # 1. Preprocess
            sentences = preprocess_text(source_text)
            
            if len(sentences) <= num_sentences:
                st.info("The text is already shorter or equal to the requested summary length!")
                st.write(source_text)
            else:
                # 2. Build Matrix
                sim_matrix = build_similarity_matrix(sentences)
                
                # 3. Summarize
                if algorithm == "TextRank":
                    summary = textrank_summarize(sentences, sim_matrix, num_sentences)
                elif algorithm == "LexRank":
                    summary = lexrank_summarize(sentences, sim_matrix, num_sentences)
                elif algorithm == "HITS":
                    summary = hits_summarize(sentences, sim_matrix, num_sentences)
                
                # Show Output
                st.success("Summary Generated!")
                st.write("### Summary:")
                st.info(summary)
                
                # Show Details
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Original Length", f"{len(source_text.split())} words")
                with col2:
                    st.metric("Summary Length", f"{len(summary.split())} words")
