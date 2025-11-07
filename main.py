import base64
import json
import os
from dataclasses import dataclass
from typing import Iterable, List, Tuple

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


@dataclass
class Flashcard:
    question: str
    answer: str


class FlashcardGenerator:
    """Generate JSON flashcards using a LangChain Expression Language pipeline."""

    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.2) -> None:
        prompt = PromptTemplate(
            input_variables=["source_text", "count", "extra_context"],
            template=(
                "You are an assistant that turns study material into flashcards.\n"
                "Create {count} concise question and answer pairs.\n"
                "Return the result as valid JSON with this structure:\n"
                "{{\n"
                '  "flashcards": [\n'
                '    {{"question": "Question text", "answer": "Answer text"}}\n'
                "  ],\n"
                '  "ethical_consideration": "Note about model bias or possible inaccuracies."\n'
                "}}\n"
                "Questions should target key concepts. Answers should stay under three sentences.\n"
                "Always remind the student to verify information because the model can be biased or incorrect.\n"
                "Use this supplemental context when relevant:\n"
                "{extra_context}\n\n"
                "Study material:\n"
                "{source_text}\n"
            ),
        )
        model = ChatOpenAI(model_name=model_name, temperature=temperature)
        self.chain = prompt | model | StrOutputParser()

    def generate(
        self,
        text: str,
        count: int,
        *,
        extra_context: str = "",
    ) -> Tuple[List[Flashcard], str]:
        if not text or not text.strip():
            raise ValueError("Study material is empty; provide notes or a summary.")

        capped_count = max(1, min(count, 20))
        raw_output = self.chain.invoke(
            {"source_text": text.strip(), "count": capped_count, "extra_context": extra_context.strip()}
        )

        try:
            payload = json.loads(raw_output)
        except json.JSONDecodeError as exc:
            raise ValueError("Model output could not be parsed as JSON.") from exc

        flashcards_data = payload.get("flashcards", [])
        flashcards: List[Flashcard] = []
        for item in flashcards_data:
            question = str(item.get("question", "")).strip()
            answer = str(item.get("answer", "")).strip()
            if question and answer:
                flashcards.append(Flashcard(question=question, answer=answer))

        if not flashcards:
            raise ValueError("Model did not return any flashcards.")

        ethical_note = str(payload.get("ethical_consideration", "")).strip()
        if not ethical_note:
            ethical_note = (
                "Language models may reproduce biases or inaccuracies. "
                "Cross-check flashcards with trusted sources."
            )

        return flashcards, ethical_note


class StudyChatAssistant:
    """Utility class to manage the shared embeddings/vector store and image transcription."""

    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.2) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.base_model = ChatOpenAI(model_name=model_name, temperature=temperature)
        self.embeddings = OpenAIEmbeddings()
        self.vector_store = InMemoryVectorStore(embedding=self.embeddings)
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=120)
        self.document_count = 0

    def ingest_text(self, text: str, *, source: str = "notes") -> int:
        cleaned = text.strip()
        if not cleaned:
            return 0
        chunks = self.splitter.split_text(cleaned)
        documents = [
            Document(page_content=chunk, metadata={"source": source, "chunk": str(index)})
            for index, chunk in enumerate(chunks)
        ]
        if documents:
            self.vector_store.add_documents(documents)
            self.document_count += len(documents)
        return len(documents)

    def describe_image(self, image_bytes: bytes, mime_type: str) -> str:
        encoded = base64.b64encode(image_bytes).decode("utf-8")
        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": "Extract the key study notes from this image. Respond with plain text bullet points.",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                },
            ]
        )
        response = self.base_model.invoke([message])
        return response.content if isinstance(response, AIMessage) else str(response)

    def ingest_image(self, image_bytes: bytes, *, filename: str = "uploaded-image", mime_type: str = "image/png") -> int:
        description = self.describe_image(image_bytes, mime_type)
        return self.ingest_text(description, source=filename)

    def retrieve(self, question: str, top_k: int = 4) -> List[Document]:
        if self.document_count == 0:
            return []
        retriever = self.vector_store.as_retriever(search_kwargs={"k": top_k})
        return retriever.invoke(question)

    def harvest_context(self, top_k: int = 5) -> str:
        docs = self.retrieve("core concepts for revision", top_k=top_k)
        return format_docs(docs)

def format_docs(docs: Iterable[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def run_streamlit_app() -> None:
    import streamlit as st

    st.set_page_config(page_title="AI Study Assistant", page_icon=":books:", layout="centered")
    st.title("AI Study Assistant")

    default_model = os.environ.get("FLASHCARD_DEFAULT_MODEL", "gpt-4o-mini")
    try:
        default_temperature = float(os.environ.get("FLASHCARD_TEMPERATURE", "0.2"))
    except ValueError:
        default_temperature = 0.2

    if "assistant" not in st.session_state or st.session_state["assistant_model"] != (default_model, default_temperature):
        st.session_state["assistant"] = StudyChatAssistant(model_name=default_model, temperature=default_temperature)
        st.session_state["assistant_model"] = (default_model, default_temperature)
        st.session_state["chat_session_id"] = "streamlit"

    assistant: StudyChatAssistant = st.session_state["assistant"]

    if st.button("Reset knowledge & chat"):
        st.session_state["assistant"] = StudyChatAssistant(model_name=default_model, temperature=default_temperature)
        st.session_state["assistant_model"] = (default_model, default_temperature)
        st.session_state["chat_session_id"] = "streamlit"
        assistant = st.session_state["assistant"]
        st.success("Assistant reset. Add notes again if needed.")

    st.caption(f"Indexed note chunks: {assistant.document_count}")

    tab_flashcards, tab_chat = st.tabs(["Flashcards", "Chat"])

    with tab_flashcards:
        st.write("Paste notes and generate study cards in one step.")
        notes_sections: List[str] = []
        text_notes = st.text_area(
            "Notes",
            height=180,
            placeholder="Paste the concepts you want to revise...",
        )
        if text_notes.strip():
            notes_sections.append(text_notes.strip())

        uploaded_file = st.file_uploader("Attach text file (optional)", type=["txt", "md"], key="flashcard_file")
        if uploaded_file is not None:
            try:
                file_text = uploaded_file.getvalue().decode("utf-8").strip()
                if file_text:
                    notes_sections.append(file_text)
            except UnicodeDecodeError:
                st.error("Uploaded text file could not be decoded as UTF-8.")

        uploaded_image = st.file_uploader("Attach notes image (optional)", type=["png", "jpg", "jpeg"], key="flashcard_image")
        if uploaded_image is not None:
            try:
                image_summary = assistant.describe_image(uploaded_image.getvalue(), uploaded_image.type)
                if image_summary:
                    notes_sections.append(f"Image summary:\n{image_summary}")
            except Exception as exc:
                st.warning(f"Image could not be processed: {exc}")

        card_total = st.slider("Number of flashcards", min_value=1, max_value=20, value=5)

        col_make, col_make_store = st.columns(2)
        with col_make:
            make_cards = st.button("Generate flashcards", type="primary")
        with col_make_store:
            make_and_store = st.button("Generate & add to knowledge", type="secondary")

        if make_cards or make_and_store:
            combined_notes = "\n\n".join(notes_sections).strip()
            if not combined_notes:
                st.warning("Please add some notes first.")
            else:
                extra_context = assistant.harvest_context() if assistant.document_count else ""
                generator = FlashcardGenerator(model_name=default_model, temperature=default_temperature)
                with st.spinner("Generating flashcards..."):
                    try:
                        flashcards, ethical_note = generator.generate(
                            combined_notes,
                            card_total,
                            extra_context=extra_context,
                        )
                    except Exception as exc:
                        st.error(f"Failed to generate flashcards: {exc}")
                        return

                for index, card in enumerate(flashcards, start=1):
                    st.markdown(f"**Flashcard {index}**")
                    st.write(f"**Q:** {card.question}")
                    st.write(f"**A:** {card.answer}")
                    st.divider()

                st.write("**Ethical consideration**")
                st.info(ethical_note)

                if make_and_store:
                    added_chunks = assistant.ingest_text(combined_notes, source="flashcard-input")
                    if added_chunks:
                        st.success(f"Added {added_chunks} chunk(s) to indexed notes.")

    with tab_chat:
        st.write("Chat with the knowledge base you have indexed above.")

        chat_history: List[Tuple[str, str]] = st.session_state.setdefault("kb_chat_history", [])
        for role, text in chat_history:
            prefix = "You" if role == "user" else "Assistant"
            st.markdown(f"**{prefix}:** {text}")

        prompt = st.chat_input("Ask about your notes")
        if prompt:
            st.markdown(f"**You:** {prompt}")

            with st.spinner("Searching indexed notes..."):
                docs = assistant.retrieve(prompt)

            if not docs:
                response = "No matching notes found. Add material to the knowledge base and try again."
            else:
                snippets = []
                for index, doc in enumerate(docs, start=1):
                    source = doc.metadata.get("source", "notes")
                    excerpt = doc.page_content.strip()
                    if len(excerpt) > 400:
                        excerpt = excerpt[:400].rstrip() + "..."
                    snippets.append(f"{index}. **{source}:** {excerpt}")
                response = "Top matches from your knowledge base:\n\n" + "\n\n".join(snippets)

            st.markdown(f"**Assistant:** {response}")

            chat_history.extend([("user", prompt), ("assistant", response)])
            st.session_state["kb_chat_history"] = chat_history


def main() -> None:
    run_streamlit_app()


if __name__ == "__main__":
    main()
