
from src.store_search import search


queries = [
    "What is machine learning?",
    "How does deep learning work?",
    "What are the applications of artificial intelligence?",
    "Explain neural networks and their architecture.",
    "What is natural language processing?",
    "How does a transformer model work?",
    "What is quantum computing?",
    "Explain the concept of quantum mechanics.",
    "What are the applications of computer vision?",
    "How does data mining work?"
]


for i, query in enumerate(queries, start=1):

    print("\n" + "=" * 80)
    print(f"TEST {i}")
    print("=" * 80)

    search(
        query=query,
        top_k=3
    )


# Test metadata filtering
print("\n" + "=" * 80)
print("DOCUMENT TYPE FILTER TEST")
print("=" * 80)

search(
    query="What are the applications of artificial intelligence?",
    top_k=3,
    filters={"file_type": "PDF"}
)
