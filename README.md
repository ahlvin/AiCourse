AI Study Assistant (Flashcard Generator)
=======================================

Use Case
--------
Students paste lecture notes or textbook summaries into the tool to produce concise question/answer flashcards for revision. The model also highlights an ethical reminder so learners remember to verify content and stay mindful of potential bias.

Key Features
------------
- LangChain pipeline that prompts an OpenAI chat model for structured flashcards.
- JSON validation layer to guard against malformed model output.
- Streamlined single-column Streamlit UI with a knowledge base form and mode selector.
- Built-in ethical consideration line stressing the need to cross-check model answers.
- Retrieval-only chat tab that surfaces answers from the indexed knowledge base.
- In-memory vector store backed by OpenAI embeddings for fast semantic lookup of uploaded notes.
- Multimodal note intake: attach images of slides or hand-written notes and the model extracts text before indexing or flashcard generation.

Getting Started
---------------
1. Create a `.env` file with `OPENAI_API_KEY=...`.
2. Install dependencies: `python -m pip install -r requirements.txt` (or `python -m pip install langchain langchain-openai python-dotenv streamlit langchain-text-splitters`).
3. (Optional) Set `FLASHCARD_DEFAULT_MODEL` in the environment to change the default Streamlit model selector.

Usage
-----
Streamlit UI:

```bash
streamlit run main.py
```

- In the app: use the **Flashcards** tab to paste notes (optionally add them to the indexed knowledge) or switch to **Chat** for retrieval-backed Q&A.

Ethical Considerations
----------------------
Large language models can introduce factual errors, outdated information, or biased framing. Always verify flashcards against trusted sources before relying on them for exams or assignments.

Explanation of GenAI Utilization
--------------------------------
The flashcard assistant wraps LangChain prompt templates around an OpenAI chat model. Notes are provided as context, and the model is steered to emit structured JSON containing question/answer pairs plus an ethical reminder. A companion chat workflow simply queries the embedded notes and shows the top snippets so you can review the indexed knowledge without issuing new LLM calls.

How GenAI Tools Were Applied
----------------------------
- **LangChain PromptTemplate** supplies the LLM with instructions and placeholders for study material and desired card count.
- **ChatOpenAI** (OpenAI API) generates draft flashcards using the configured chat model.
- **StrOutputParser** simplifies the LangChain pipeline by returning raw JSON text that the app validates before displaying.
- **InMemoryVectorStore + OpenAIEmbeddings** power semantic search across indexed notes for RAG responses and flashcard enrichment.
- **Vision-enabled ChatOpenAI calls** turn uploaded study images into text snippets that feed both the retriever and flashcard generator.

LangChain Concepts Implemented
------------------------------
- Chains composed with LCEL (`PromptTemplate | ChatOpenAI | StrOutputParser`).
- Retrieval-Augmented Generation via in-memory embeddings and retriever chaining.
- Multimodal ingestion for text + images.

Requirements Defined
--------------------
- **Student user:** As a student, I want to paste my study notes and receive accurate flashcards so that I can revise quickly before exams.
- **Instructor user:** As an instructor, I want to generate flashcards from my lecture summaries so I can share ready-made study aids with my class.
- **Ethics-conscious learner:** As a learner concerned about AI accuracy, I want to see a clear ethical reminder so I remember to verify every flashcard with trusted sources.
