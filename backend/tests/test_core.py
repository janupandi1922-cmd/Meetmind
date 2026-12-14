"""Small dependency-light tests for text processing helpers."""
from app.main import chunk_text, extract_text


def test_chunk_text_overlaps_and_covers_content():
    words = [f"w{i}" for i in range(2200)]
    chunks = chunk_text(" ".join(words), size=900, overlap=140)
    assert len(chunks) == 3
    assert chunks[0].split()[-1] == chunks[1].split()[139]
    assert "w2199" in chunks[-1]


def test_extract_text_plain_text():
    text = extract_text("sample.txt", b"Python FastAPI and retrieval augmented generation experience.")
    assert "FastAPI" in text
