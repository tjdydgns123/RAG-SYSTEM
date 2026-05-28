from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

COLLECTION = "test_bg"

emb = OllamaEmbeddings(model="bge-m3")
llm = ChatOllama(model="qwen2.5:7b")

client = QdrantClient(url="http://localhost:6333")

if not client.collection_exists(COLLECTION):
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
    )

store = QdrantVectorStore(client=client, collection_name=COLLECTION, embedding=emb)

store.add_texts([
    "bizbee ERP는 AngularJS 1.6 기반의 SPA 프론트엔드이다.",
    "Qdrant는 Rust로 만든 벡터 데이터베이스이다.",
    "Ollama는 로컬에서 LLM을 실행시켜주는 런타임이다.",
    "nomic-embed-text는 768차원 임베딩 모델이다.",
])

question = "ERP 프론트는 무슨 프레임워크로 만들어졌어?"
docs = store.similarity_search(question, k=2)

print("=== 검색된 문서 ===")
for d in docs:
    print("-", d.page_content)

context = "\n".join(d.page_content for d in docs)
prompt = f"다음 문맥을 참고해 한국어로 답변해줘.\n\n[문맥]\n{context}\n\n[질문]\n{question}"

print("\n=== LLM 답변 ===")
print(llm.invoke(prompt).content)