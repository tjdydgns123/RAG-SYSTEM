# RAG-SYSTEM

로컬 환경에서 동작하는 **Hybrid RAG (Retrieval-Augmented Generation)** 시스템 토이 프로젝트.

문서를 벡터 DB에 적재하고, Dense + Sparse 하이브리드 검색 → Reranker 재정렬 → LLM 답변 생성까지의 파이프라인을 직접 구성한 예제입니다.

## 기술 스택

- **Python**
- **Ollama** — 로컬 LLM 런타임 (`qwen2.5:3b`, 임베딩 모델 `bge-m3`)
- **Qdrant** — 벡터 데이터베이스 (Dense + Sparse 하이브리드 인덱스)
- **LangChain** — 문서 로딩, 청킹, 벡터스토어 추상화
- **FastEmbed (BM25)** — Sparse 임베딩
- **FlagEmbedding** — Cross-Encoder Reranker

## 파이프라인

```
[문서(PDF/TXT/MD)]
      │
      ▼
 PyMuPDFLoader / TextLoader  ← 로딩
      │
      ▼
 RecursiveCharacterTextSplitter  ← 청킹 (600자 / 150자 overlap)
      │
      ▼
 bge-m3 (dense) + BM25 (sparse) ← 하이브리드 임베딩
      │
      ▼
   Qdrant 적재 (upsert, 결정적 ID로 중복 방지)
      │
      ▼
[질의] → Hybrid Search (top 10) → Reranker (top 3) → LLM 답변 생성
```

## 파일 구성

| 파일 | 설명 |
|------|------|
| `ingest.py` | `docs/` 폴더의 문서를 청킹·임베딩하여 Qdrant에 적재 |
| `query.py` | 질의를 받아 하이브리드 검색 + 재랭킹 + LLM 답변 |
| `test.py` | 간단한 동작 확인용 미니 예제 |
| `docs/` | 적재 대상 문서 |

## 실행 전 준비

1. **Ollama** 설치 및 모델 다운로드
   ```bash
   ollama pull bge-m3
   ollama pull qwen2.5:3b
   ```

2. **Qdrant** 실행 (Docker)
   ```bash
   docker run -d -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
   ```

3. **Python 의존성 설치**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate     # Windows
   pip install -r requirements.txt
   ```

## 사용법

```bash
# 1) 문서 적재
python ingest.py

# 2) 질의
python query.py "회사 휴가 정책이 뭐야?"
```

## 주요 파라미터

| 위치 | 값 | 의미 |
|------|-----|------|
| `ingest.py` `chunk_size` | 600 | 청크 글자 수 |
| `ingest.py` `chunk_overlap` | 150 | 청크 간 겹침 (문맥 유지) |
| `query.py` `CANDIDATES` | 10 | 1차 검색 후보 수 |
| `query.py` `TOP_K` | 3 | 재랭킹 후 LLM에 전달할 청크 수 |
