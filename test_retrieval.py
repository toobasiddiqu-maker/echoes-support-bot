"""Retrieval tests — no Groq key needed. Run: python test_retrieval.py"""
from rag import Retriever, load_chunks

CASES = [
    ("meal photo calories points", "03-smart-plate.md", True),
    ("I paid where is my code", "05-access-codes-and-troubleshooting.md", True),
    ("How do I install Echoes Diary on my phone?", "04-echoes-diary-app.md", True),
    ("can I get a refund", "06-refund-policy.md", True),
    ("kids planner price", "02-products-planners-diary.md", True),
    ("How do I get my planner after buying?", ("01-store-and-delivery.md", "02-products-planners-diary.md"), True),
    ("what is the weather today", None, False),
    ("help me with my maths homework", None, False),
]

if __name__ == "__main__":
    chunks = load_chunks()
    retriever = Retriever(chunks)
    print(f"Chunks: {len(chunks)} | Semantic (embeddings+FAISS): {retriever.semantic_ready}")
    passed = 0
    for query, expected_source, expected_covered in CASES:
        results, covered = retriever.search(query, top_k=3)
        top = results[0] if results else {"source": "-", "score": 0, "semantic": 0, "keyword": 0}
        expected = (expected_source,) if isinstance(expected_source, str) else (expected_source or ())
        ok = covered == expected_covered and (
            not expected or any(r["source"] in expected for r in results[:2])
        )
        passed += ok
        print(
            f"{'PASS' if ok else 'FAIL'} | {query!r} -> top={top['source']} "
            f"score={top['score']} sem={top['semantic']} kw={top['keyword']} covered={covered}"
        )
    print(f"\n{passed}/{len(CASES)} passed")
