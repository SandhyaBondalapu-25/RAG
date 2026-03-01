"""
RAG QA Pipeline — orchestrates retrieval and answer generation.

Uses:
  • HuggingFace Transformers (local, Seq2Seq model) as the LLM
  • FAISS vector store for context retrieval
  • LangChain RetrievalQA chain to glue everything together
"""

from __future__ import annotations

from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFacePipeline
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    pipeline as hf_pipeline,
)

from src.embeddings import EmbeddingModel
from src.vectordb import VectorDatabase
from src.utils import (
    logger,
    LLM_MODEL_NAME,
    LLM_MAX_LENGTH,
    LLM_TEMPERATURE,
    RETRIEVAL_TOP_K,
    LLM_PROVIDER,
    GOOGLE_API_KEY,
)

# ── Prompt Template ─────────────────────────────────────────────────────────
QA_PROMPT_TEMPLATE = """\
Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know — do not
try to make up an answer.  Keep your answer concise and informative.

Context:
{context}

Question: {question}

Answer:"""

QA_PROMPT = PromptTemplate(
    template=QA_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)


class RAGPipeline:
    """End‑to‑end Retrieval‑Augmented Generation pipeline."""

    def __init__(
        self,
        llm_model_name: str = LLM_MODEL_NAME,
        max_length: int = LLM_MAX_LENGTH,
        temperature: float = LLM_TEMPERATURE,
        top_k: int = RETRIEVAL_TOP_K,
        embedding_model: EmbeddingModel | None = None,
        vector_db: VectorDatabase | None = None,
    ) -> None:
        self.llm_model_name = llm_model_name
        self.max_length = max_length
        self.temperature = temperature
        self.top_k = top_k

        # Embedding model & vector DB
        self.embedding_model = embedding_model or EmbeddingModel()
        self.vector_db = vector_db or VectorDatabase(
            embedding_model=self.embedding_model
        )

        # LLM
        self.llm = self._build_llm()

        # RetrievalQA chain (built lazily after an index is available)
        self._chain: RetrievalQA | None = None

    # ── LLM setup ───────────────────────────────────────────────────────
    def _build_llm(self):
        if LLM_PROVIDER == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            logger.info("Loading Google Gemini LLM…")
            if not GOOGLE_API_KEY:
                raise ValueError(
                    "GOOGLE_API_KEY is not set. Get a free key at "
                    "https://aistudio.google.com/apikey"
                )
            llm = ChatGoogleGenerativeAI(
                model="gemini-2.0-flash",
                google_api_key=GOOGLE_API_KEY,
                temperature=self.temperature,
                max_output_tokens=self.max_length,
            )
            logger.info("Google Gemini LLM loaded successfully")
            return llm
        else:
            logger.info("Loading local HuggingFace LLM: %s …", self.llm_model_name)
            tokenizer = AutoTokenizer.from_pretrained(self.llm_model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(self.llm_model_name)

            pipe = hf_pipeline(
                "text2text-generation",
                model=model,
                tokenizer=tokenizer,
                max_length=self.max_length,
                temperature=self.temperature,
                top_p=0.95,
                repetition_penalty=1.15,
                truncation=True,
            )
            llm = HuggingFacePipeline(pipeline=pipe)
            logger.info("LLM loaded successfully")
            return llm

    # ── Chain setup ─────────────────────────────────────────────────────
    def _build_chain(self) -> None:
        retriever = self.vector_db.as_retriever(top_k=self.top_k)
        self._chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": QA_PROMPT},
        )
        logger.info("RetrievalQA chain built")

    # ── Public API ──────────────────────────────────────────────────────
    def load_index(self) -> None:
        """Load a previously‑saved FAISS index and build the QA chain."""
        self.vector_db.load()
        self._build_chain()

    def build_index(self, documents) -> None:
        """Create a FAISS index from *documents*, persist it, and build chain."""
        self.vector_db.create_from_documents(documents)
        self.vector_db.save()
        self._build_chain()

    def ask(self, question: str) -> dict:
        """Ask a question and return answer + source documents."""
        if self._chain is None:
            if self.vector_db.index_exists():
                self.load_index()
            else:
                raise RuntimeError(
                    "No index found. Please ingest documents first."
                )

        result = self._chain.invoke({"query": question})

        sources = [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
            }
            for doc in result.get("source_documents", [])
        ]

        return {
            "question": question,
            "answer": result["result"],
            "sources": sources,
        }
