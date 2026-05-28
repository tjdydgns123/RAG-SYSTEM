import sys
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse
from qdrant_client import QdrantClient
from FlagEmbedding import FlagReranker

COLLECTION = "kb_hybrid1"
EMBED_MODEL = "bge-m3"
SPARSE_MODEL = "Qdrant/bm25"

CANDIDATES = 10   # 1차 검색에서 뽑을 후보 수
TOP_K = 3         # 재랭킹 후 LLM에 줄 최종 개수

client = QdrantClient(url="http://localhost:6333")
emb = OllamaEmbeddings(model=EMBED_MODEL)
dense_emb = OllamaEmbeddings(model=EMBED_MODEL)
sparse_emb = FastEmbedSparse(model_name=SPARSE_MODEL)
llm = ChatOllama(model="qwen2.5:3b", temperature=0.1)
store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION,
    embedding=dense_emb,
    sparse_embedding=sparse_emb,
    retrieval_mode=RetrievalMode.HYBRID,
    vector_name="dense",
    sparse_vector_name="sparse",
)

def ask(question: str):
    print(f"[debug] 질문: {question}")
    # 1차: Hybrid 검색 (후보 많이)
    t0 = time.time()
    candidates = store.similarity_search_with_score(question, k=CANDIDATES)
    t1 = time.time()

    # 2차: Reranker로 재정렬
    pairs = [[question, doc.page_content] for doc, _ in candidates]
    rerank_scores = reranker.compute_score(pairs, normalize=True)
    reranked = sorted(
        zip(candidates, rerank_scores),
        key=lambda x: x[1], reverse=True
    )[:TOP_K]
    t2 = time.time()

    # 비교 출력
    print(f"\n=== 1차 Hybrid 순위 (top {CANDIDATES}) ===")
    for i, (doc, score) in enumerate(candidates, 1):
        print(f"  [{i}] p.{doc.metadata.get('page')} (rrf={score:.3f})")

    print(f"\n=== 2차 Rerank 후 top {TOP_K} ===")
    for i, ((doc, _), rscore) in enumerate(reranked, 1):
        print(f"  [{i}] p.{doc.metadata.get('page')} (rerank={rscore:.3f})")

    # LLM에 줄 컨텍스트
    blocks = []
    for i, ((doc, _), rscore) in enumerate(reranked, 1):
        src = doc.metadata.get("filename", "?")
        page = doc.metadata.get("page", "?")
        blocks.append(f"[{i}] ({src} p.{page})\n{doc.page_content}")
    context = "\n\n".join(blocks)

    prompt = f"""너는 사내 문서를 기반으로 답하는 어시스턴트다.
아래 [문맥]에서 질문과 관련된 정보를 찾아 한국어로 답하라.
질문 단어와 정확히 일치하지 않아도, 의미상 관련된 정보가 있으면 활용해라.
각 문장 끝에 [번호]로 출처를 표기해라.
관련 정보가 전혀 없을 때만 "문서에서 찾지 못했습니다"라고 답해라.

[문맥]
{context}

[질문]
{question}
[답변]"""
    print("\n=== 검색된 청크 내용 ===")
    for i, (doc, score) in enumerate(results, 1):
        print(f"\n--- [{i}] {doc.metadata.get('filename')} p.{doc.metadata.get('page')} ---")
        print(doc.page_content[:400])

    answer = llm.invoke(prompt).content
    print("=== 답변 ===")
    t3 = time.time()
    for chunk in llm.stream(prompt):
        print(chunk.content, end="", flush=True)
    t4 = time.time()

    print(f"\n\n[시간] 검색 {t1-t0:.2f}s | 재랭킹 {t2-t1:.2f}s | 생성 {t4-t3:.2f}s")

if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "회사 휴가 정책이 뭐야?"
    ask(q)