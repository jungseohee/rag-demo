print("ChromaDB + OpenAI API RAG Example")
print("Loading Libraries.... take some time...")

import os
import torch
import chromadb
from transformers import AutoTokenizer, AutoModel
from dotenv import load_dotenv
from openai import OpenAI
import streamlit as st
from pathlib import Path

# =========================
# 0) 설정
# =========================
load_dotenv(Path(__file__).resolve().parent / ".gitignore" / ".env")

EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
PERSIST_DIR      = "./mychroma"  # chromadb PersistentClient 경로
COLLECTION_NAME  = "HYWU-RuleDocuments"     # 기존 컬렉션 이름
TOP_K            = 3
LLM_MODEL        = "gpt-5.5"

SYSTEM_PROMPT = (
    "한양여자대학교의 학칙 규정에 대한 내용입니다. "
    "질문과 관련되어 제공된 아래 내용을 참고해서 답변해 주세요."
    # "If unsure, say '모르겠습니다'. 간결하게 요약을 먼저 말해주고, 조건이 있다면 조건별로 설명해 주세요."
)

# =========================
# 1) HuggingFace 임베딩 모델 로드
#    (기존 인덱스 생성 시 사용한 모델과 반드시 동일해야 함)
# =========================
print("VectorDB embedding model Loading...")
tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
embed_model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
embed_model.eval()


def embed_text(text: str) -> list[float]:
    """텍스트 1개 -> 임베딩 벡터 (기존 방식 그대로: last_hidden_state mean pooling)"""
    with torch.no_grad():
        tokens = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )
        outputs = embed_model(**tokens)
        vec = outputs.last_hidden_state.mean(dim=1).squeeze()
    return vec.tolist()          # chromadb는 list[float]를 받음


# =========================
# 2) 기존 ChromaDB 컬렉션 로드 (langchain 없이 chromadb 직접 사용)
# =========================
print("ChromaDB Loading...")
chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)
collection = chroma_client.get_collection(name=COLLECTION_NAME)
print(f"  collection '{COLLECTION_NAME}' : {collection.count()} documents")


# =========================
# 3) Retriever 함수
# =========================
def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    result = collection.query(
        query_embeddings=[embed_text(question)],   # 직접 임베딩해서 전달
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    # result의 각 값은 "쿼리 개수" 만큼의 이중 리스트 -> [0]만 사용
    docs = []
    for doc_id, text, meta, dist in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        docs.append({"id": doc_id, "content": text, "metadata": meta, "distance": dist})
    return docs


# =========================
# 4) OpenAI 클라이언트
# =========================
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))


# =========================
# 5) RAG 실행 함수
# =========================
def rag_chain(question: str) -> str:
    # (1) 유사 문서 검색
    docs = retrieve(question)
    context = "\n".join(d["content"] for d in docs)

    print("=" * 20, "RAG 검색 결과", "=" * 20)
    print(context)
    # 필요하면 id / metadata / distance 확인
    # for d in docs: print(d["id"], d["metadata"], d["distance"])

    # (2) 프롬프트 구성 : system(지침) + user(질문/컨텍스트)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}\nContext:\n{context}\nAnswer:"},
    ]

    print("------------")
    # (3) LLM 호출
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0,
    )

    usage = response.usage
    print(f"input_tokens={usage.prompt_tokens}, "
          f"output_tokens={usage.completion_tokens}, "
          f"total_tokens={usage.total_tokens}")
    print("------------")

    return response.choices[0].message.content


# =========================
# 6) 실행
# =========================
st.title("한양여자대학교 학칙 챗봇")
st.caption("학칙에 대해 질문하면 관련 문서를 검색해 답변합니다.")

# 사용자 세션마다 화면에 표시할 대화 저장
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Streamlit이 스크립트를 다시 실행해도 기존 대화를 다시 표시
for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 새 질문을 제출했을 때만 RAG 실행
question = st.chat_input("예: 휴학 신청에 필요한 서류는 무엇인가요?")

if question and question.strip():
    question = question.strip()
    st.session_state["messages"].append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("관련 학칙을 검색하고 답변을 작성하는 중입니다..."):
                answer = rag_chain(question)
        except Exception as exc:
            # 상세 오류는 서버 터미널에서 확인
            print(f"RAG 실행 오류: {type(exc).__name__}: {exc}")
            st.error("답변을 생성하지 못했습니다. 실행 터미널의 오류를 확인해 주세요.")
        else:
            answer = answer or "답변이 비어 있습니다. 질문을 다시 입력해 주세요."
            st.markdown(answer)
            st.session_state["messages"].append(
                {"role": "assistant", "content": answer}
            )