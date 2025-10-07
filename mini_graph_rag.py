import os
import PyPDF2
import spacy
import networkx as nx
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict

# Step 1: Load and Chunk Text from PDFs
def load_and_chunk_pdf(pdf_path: str, chunk_size: int = 500) -> List[str]:
    """
    Load text from a PDF and split it into chunks of a specified size.
    """
    text = ""
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text += page.extract_text()

    # Split text into chunks
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    return chunks

# Step 2: Entity Extraction with spaCy
def extract_entities(text: str, nlp) -> List[str]:
    """
    Extract named entities from text using spaCy.
    """
    doc = nlp(text)
    entities = [ent.text for ent in doc.ents]
    return entities

# Step 3: Build Knowledge Graph
def build_knowledge_graph(chunks: List[str], nlp) -> nx.Graph:
    """
    Build a knowledge graph where entities are nodes and co-occurrence in chunks are edges.
    """
    graph = nx.Graph()

    for chunk in chunks:
        entities = extract_entities(chunk, nlp)
        for i, entity in enumerate(entities):
            for j in range(i + 1, len(entities)):
                graph.add_edge(entity, entities[j])

    return graph

# Step 4: Query Processing
def process_query(query: str, graph: nx.Graph, chunks: List[str], nlp) -> List[str]:
    """
    Process a user query to find related entities and retrieve relevant chunks.
    """
    query_entities = extract_entities(query, nlp)
    related_entities = set()

    for entity in query_entities:
        if entity in graph:
            related_entities.update(nx.single_source_shortest_path_length(graph, entity).keys())

    # Retrieve chunks mentioning related entities
    relevant_chunks = [chunk for chunk in chunks if any(entity in chunk for entity in related_entities)]
    return relevant_chunks

# Step 5: Graph Visualization
def visualize_graph(graph: nx.Graph, output_path: str = "graph.png"):
    """
    Visualize the knowledge graph using matplotlib.
    """
    plt.figure(figsize=(12, 12))
    pos = nx.spring_layout(graph)
    nx.draw(graph, pos, with_labels=True, node_size=2000, node_color="lightblue", font_size=10, font_weight="bold")
    plt.savefig(output_path)
    plt.show()

# Main Function to Integrate All Steps
def main():
    # Load spaCy model
    nlp = spacy.load("en_core_web_sm")

    # Step 1: Load and chunk PDF
    pdf_path = "lab.pdf"  # Replace with your PDF path
    chunks = load_and_chunk_pdf(pdf_path)

    # Step 2 & 3: Build knowledge graph
    graph = build_knowledge_graph(chunks, nlp)

    # Step 4: Process a user query
    query = "What is the role of AI in healthcare?"  # Example query
    relevant_chunks = process_query(query, graph, chunks, nlp)

    # Print relevant chunks
    print("\nRelevant Chunks:")
    for chunk in relevant_chunks:
        print("-", chunk)

    # Step 5: Visualize the graph
    visualize_graph(graph)

if __name__ == "__main__":
    main()