import hashlib 
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import  Distance, VectorParams, SparseVectorParams
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse

DOCS_DIR = Path("docs")
COLLECTION = "kb_hybrid1"
EMBED_MODEL = "bge-m3"
EMBED_DIM = 1024
SPARSE_MODEL = "Qdrant/bm25"

dense_emb = OllamaEmbeddings(model=EMBED_MODEL)
sparse_emb = FastEmbedSparse(model_name=SPARSE_MODEL)

print(">>> ingest.py 시작")

# 1) 문서 로딩 - 확장자별 로더 분기
def load_all(folder: Path):
    docs = []
    for path in folder.rglob("*"):
        if path.suffix.lower() == ".pdf":
            docs += PyMuPDFLoader(str(path)).load()
        elif path.suffix.lower() in (".txt", ".md"):
            docs += TextLoader(str(path), encoding="utf-8").load()
    return docs

# 2) 청킹 - 긴 문서를 검색 단위로 잘게 자름
splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,        # 청크당 글자 수
    chunk_overlap=150,      # 청크끼리 겹치는 부분 (문맥 유지)
    separators=["\n\n", "\n", ". ", " ", ""],
)

# 3) 결정적 ID - 같은 내용이면 같은 ID → 재실행해도 중복 안 됨
def make_id(text: str, source: str, page: int) -> str:
    key = f"{source}::{page}::{text}".encode("utf-8")
    return hashlib.md5(key).hexdigest()

def main():
    print(">>> main 시작")
    raw_docs = load_all(DOCS_DIR)
    print(f"원본 문서 {len(raw_docs)}개 로딩")

    chunks = splitter.split_documents(raw_docs)
    print(f"청크 {len(chunks)}개로 분할")

    # 메타데이터 정리 + ID 부여
    ids, texts, metadatas = [], [], []
    for c in chunks:
        src = c.metadata.get("source", "unknown")
        page = c.metadata.get("page", 0)
        ids.append(make_id(c.page_content, src, page))
        texts.append(c.page_content)
        metadatas.append({
            "source": src,
            "page": page,
            "filename": Path(src).name,
        })

    # 컬렉션 준비
    client = QdrantClient(url="http://localhost:6333")
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config={
            "dense": VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(),
            },
        )

    emb = OllamaEmbeddings(model=EMBED_MODEL)
    store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION,
        embedding=dense_emb,
        sparse_embedding=sparse_emb,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="sparse",
    )

    # upsert (같은 ID면 덮어쓰기) - 변경된 청크만 자연스럽게 반영
    store.add_texts(texts=texts, metadatas=metadatas, ids=ids)
    print(f"{len(texts)}개 청크 적재 완료")

if __name__ == "__main__":
    main()    