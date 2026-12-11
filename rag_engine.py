"""FAISS-based retrieval over campus policy PDFs, chunked by section/page."""
import argparse
import os
import re
from functools import lru_cache
from pathlib import Path

import fitz  # PyMuPDF
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS

load_dotenv()

DOCS_DIR = Path(os.getenv("DOCS_DIR", "sample_docs"))
INDEX_DIR = Path(os.getenv("FAISS_INDEX_DIR", "faiss_index"))
SECTION_RE = re.compile(r"^(Section\s+\d+\s*[:.\-].*)$", re.IGNORECASE)
MIN_PREAMBLE_CHARS = 40


def get_embeddings():
    """Return embeddings based on EMBEDDING_PROVIDER ('huggingface' | 'openai')."""
    provider = os.getenv("EMBEDDING_PROVIDER", "huggingface").lower()
    model = os.getenv("EMBEDDING_MODEL")

    if provider == "openai":
        from langchain_community.embeddings import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=model or "text-embedding-3-small",
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model or "sentence-transformers/all-MiniLM-L6-v2"
    )


def _split_sections(page_text: str) -> list[tuple[str, str]]:
    """Split one page's text into (section_name, section_text) pairs."""
    sections: list[tuple[str, list[str]]] = []
    current_name, current_lines = "General", []

    for line in page_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if SECTION_RE.match(line):
            if current_lines:
                sections.append((current_name, current_lines))
            current_name, current_lines = line, [line]
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_name, current_lines))

    result = []
    for name, lines in sections:
        text = " ".join(lines)
        if name == "General" and len(text) < MIN_PREAMBLE_CHARS:
            continue  # skip bare document titles
        result.append((name, text))
    return result


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[dict]:
    """Load all PDFs and return chunks with text + metadata."""
    pdf_paths = sorted(docs_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(
            f"No PDFs found in '{docs_dir}'. Run `python generate_docs.py` first."
        )

    chunks: list[dict] = []
    for pdf_path in pdf_paths:
        with fitz.open(pdf_path) as doc:
            for page_idx, page in enumerate(doc, start=1):
                for section_name, text in _split_sections(page.get_text()):
                    chunks.append(
                        {
                            "text": text,
                            "source": pdf_path.name,
                            "filename": pdf_path.name,
                            "page": page_idx,
                            "section": section_name,
                        }
                    )
    return chunks


def _build_index() -> FAISS:
    chunks = load_chunks()
    index = FAISS.from_texts(
        texts=[c["text"] for c in chunks],
        embedding=get_embeddings(),
        metadatas=[
            {
                "source": c["source"],
                "filename": c["filename"],
                "page": c["page"],
                "section": c["section"],
            }
            for c in chunks
        ],
    )
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    index.save_local(str(INDEX_DIR))
    return index


def _index_is_current(index: FAISS) -> bool:
    return bool(index.index_to_docstore_id) and all(
        "filename" in index.docstore.search(doc_id).metadata
        for doc_id in index.index_to_docstore_id.values()
    )


@lru_cache(maxsize=1)
def _get_index() -> FAISS:
    if INDEX_DIR.exists():
        try:
            index = FAISS.load_local(
                str(INDEX_DIR),
                get_embeddings(),
                allow_dangerous_deserialization=True,
            )
            if _index_is_current(index):
                return index
        except Exception:
            pass
    return _build_index()


def reindex() -> int:
    """Rebuild the persisted FAISS index from current PDFs."""
    _get_index.cache_clear()
    if INDEX_DIR.exists():
        for path in INDEX_DIR.iterdir():
            if path.is_file():
                path.unlink()
    index = _build_index()
    return len(index.index_to_docstore_id)


def format_citation(chunk: dict) -> str:
    """Return the exact inline citation format required by the LLM."""
    filename = chunk.get("filename") or chunk.get("source") or "Unknown"
    page = chunk.get("page", "?")
    section = chunk.get("section") or "General"
    section = re.sub(r"^Section\s+", "", section, flags=re.IGNORECASE)
    return f"[{filename}, Page {page}, Section {section}]"


def format_passage(chunk: dict) -> str:
    """Format one retrieved passage for an LLM prompt."""
    return f"{format_citation(chunk)}\n{chunk['text']}"


def retrieve_policies(query: str, top_k: int = 4) -> list[dict]:
    """Return top_k policy chunks most relevant to the query."""
    results = _get_index().similarity_search(query, k=top_k)
    return [
        {
            "text": doc.page_content,
            "source": doc.metadata["source"],
            "filename": doc.metadata.get("filename", doc.metadata["source"]),
            "page": doc.metadata["page"],
            "section": doc.metadata["section"],
        }
        for doc in results
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Campus Helpdesk RAG index")
    parser.add_argument("--reindex", action="store_true", help="Rebuild the FAISS index")
    parser.add_argument("--query", help="Run a retrieval smoke test")
    args = parser.parse_args()

    if args.reindex:
        print(f"Re-indexed {reindex()} chunks into {INDEX_DIR}")
    if args.query:
        import json

        print(json.dumps(retrieve_policies(args.query), indent=2))