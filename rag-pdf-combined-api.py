import os
import io
import re
import psycopg2

from dotenv import load_dotenv
from google import genai
from google.genai import types

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from pypdf import PdfReader
from fastapi.middleware.cors import CORSMiddleware


# ==================================================
# Load Environment Variables
# ==================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
# DB_PASSWORD = os.getenv("DB_PASSWORD")


# ==================================================
# Validate Environment Variables
# ==================================================

if not GEMINI_API_KEY:
    raise Exception("GEMINI_API_KEY is not configured")

# if not DB_PASSWORD:
#     raise Exception("DB_PASSWORD is not configured")


# ==================================================
# FastAPI Application
# ==================================================

app = FastAPI(
    title="PDF RAG AI API",
    description="PDF upload, Gemini embedding, PostgreSQL vector search and AI Question Answering API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================================================
# Gemini Client
# ==================================================

client = genai.Client(
    api_key=GEMINI_API_KEY
)


# ==================================================
# PostgreSQL Connection
# ==================================================

def get_db_connection():
    return psycopg2.connect(
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT", "5432")
    )



# ==================================================
# Document Structure / Semantic Chunking
# ==================================================

def extract_paragraphs(page_text):
    """Convert extracted page text into paragraph-like blocks."""
    normalized = page_text.replace("\r\n", "\n").replace("\r", "\n")
    raw_paragraphs = re.split(r"\n\s*\n+", normalized)
    paragraphs = []

    for raw in raw_paragraphs:
        text = re.sub(r"\s*\n\s*", " ", raw)
        text = re.sub(r"[ \t]+", " ", text).strip()
        if text:
            paragraphs.append(text)

    return paragraphs


def looks_like_heading(text):
    """Heuristic detection of common PDF heading patterns."""
    text = text.strip()

    if not text or len(text) > 120:
        return False

    if re.match(r"^(chapter|section|part)\s+[\w\d]+", text, re.I):
        return True

    if re.match(r"^\d+(\.\d+)*[\s\-\.:)]", text):
        return True

    words = text.split()

    if len(words) <= 12 and not re.search(r"[.!?]$", text):
        alpha = [w for w in words if re.search(r"[A-Za-z]", w)]

        if alpha:
            upper_ratio = sum(
                1 for w in alpha if w.upper() == w
            ) / len(alpha)

            if upper_ratio >= 0.70 or len(words) <= 8:
                return True

    return False


def extract_semantic_sections(page_paragraphs, default_title):
    """
    Group paragraphs into semantic sections using detected headings.
    """
    sections = []
    current_title = default_title
    current_paragraphs = []

    for paragraph in page_paragraphs:
        if looks_like_heading(paragraph):
            if current_paragraphs:
                sections.append({
                    "section_title": current_title,
                    "paragraphs": current_paragraphs
                })

            current_title = paragraph
            current_paragraphs = []
        else:
            current_paragraphs.append(paragraph)

    if current_paragraphs:
        sections.append({
            "section_title": current_title,
            "paragraphs": current_paragraphs
        })

    return sections


def create_semantic_chunks(section, max_chars=3000, overlap_paragraphs=1):
    """
    Create size-bounded chunks without crossing semantic sections.
    The section title is included in every chunk.
    """
    title = section["section_title"]
    paragraphs = section["paragraphs"]

    chunks = []
    current = []

    for paragraph in paragraphs:
        candidate = "\n\n".join([title] + current + [paragraph])

        if current and len(candidate) > max_chars:
            chunk_text = "\n\n".join([title] + current).strip()

            if chunk_text:
                chunks.append(chunk_text)

            current = current[-overlap_paragraphs:]

        current.append(paragraph)

    if current:
        chunk_text = "\n\n".join([title] + current).strip()
        if chunk_text:
            chunks.append(chunk_text)

    return chunks


def build_document_chunks(reader):
    """
    PDF -> Pages -> Paragraphs -> Semantic Sections -> Chunks.
    Returns chunk content plus page/section metadata.
    """
    document_chunks = []
    global_chunk_number = 1

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        if not page_text.strip():
            continue

        paragraphs = extract_paragraphs(page_text)

        sections = extract_semantic_sections(
            paragraphs,
            default_title=f"Page {page_number}"
        )

        for section in sections:
            chunks = create_semantic_chunks(
                section,
                max_chars=3000,
                overlap_paragraphs=1
            )

            for chunk in chunks:
                document_chunks.append({
                    "page_number": page_number,
                    "section_title": section["section_title"],
                    "chunk_number": global_chunk_number,
                    "content": chunk
                })
                global_chunk_number += 1

    return document_chunks


# ==================================================
# Request Model
# ==================================================

class QuestionRequest(BaseModel):
    question: str


# ==================================================
# Response Model
# ==================================================

class QuestionResponse(BaseModel):
    question: str
    answer: str


# ==================================================
# Health Check
# ==================================================

@app.get("/")
def root():
    return {
        "success": True,
        "message": "PDF RAG API is running",
        "endpoints": {
            "upload": "POST /upload-pdf",
            "question": "POST /ask"
        }
    }


# ==================================================
# UPLOAD PDF ENDPOINT
# ==================================================

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    # --------------------------------------------------
    # Validate file
    # --------------------------------------------------

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    try:

        # --------------------------------------------------
        # Read uploaded PDF
        # --------------------------------------------------

        file_content = await file.read()

        print("==========================================")
        print("File received:", file.filename)
        print("File size:", len(file_content))
        print("==========================================")

        # --------------------------------------------------
        # Create PDF reader
        # --------------------------------------------------

        pdf_stream = io.BytesIO(file_content)
        reader = PdfReader(pdf_stream)

        # --------------------------------------------------
        # PDF -> Pages -> Paragraphs -> Semantic Sections -> Chunks
        # --------------------------------------------------

        full_text = ""

        for page in reader.pages:
            text = page.extract_text() or ""
            if text:
                full_text += text + "\n"

        print("PDF text extracted successfully")
        print("Total pages:", len(reader.pages))
        print("Total characters:", len(full_text))

        if not full_text.strip():
            raise HTTPException(
                status_code=400,
                detail="Could not extract text from PDF"
            )

        document_chunks = build_document_chunks(reader)

        print("Semantic chunking completed")
        print("Total semantic chunks:", len(document_chunks))

        if not document_chunks:
            raise HTTPException(
                status_code=400,
                detail="Could not create semantic chunks from PDF"
            )

        # --------------------------------------------------
        # PostgreSQL connection
        # --------------------------------------------------

        conn = get_db_connection()
        cur = conn.cursor()

        inserted_count = 0

        try:

            # --------------------------------------------------
            # Generate embeddings and insert chunks
            # --------------------------------------------------

            for chunk_info in document_chunks:

                print(
                    f"Processing chunk {chunk_info['chunk_number']}/{len(document_chunks)} "
                    f"(page {chunk_info['page_number']}, section: {chunk_info['section_title']})"
                )

                # --------------------------------------------------
                # Generate Gemini embedding
                # --------------------------------------------------

                chunk = chunk_info["content"]

                emb = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=chunk,
                    config={
                        "output_dimensionality": 768
                    }
                )

                vector = emb.embeddings[0].values

                print(
                    "Vector dimensions:",
                    len(vector)
                )

                # --------------------------------------------------
                # Convert vector to pgvector format
                # --------------------------------------------------

                vector_str = (
                    "["
                    + ",".join(map(str, vector))
                    + "]"
                )

                # --------------------------------------------------
                # Insert into PostgreSQL
                # --------------------------------------------------

                cur.execute(
                    """
                    INSERT INTO blog_post_pdf
                        (title, content, embedding, file_name, chunk_number)
                    VALUES
                        (%s, %s, %s::vector, %s, %s)
                    """,
                    (
                        f"{file.filename} - {chunk_info['section_title']} - Chunk {chunk_info['chunk_number']}",
                        chunk,
                        vector_str,
                        file.filename,
                        chunk_info["chunk_number"]
                    )
                )

                inserted_count += 1

            # --------------------------------------------------
            # Commit transaction
            # --------------------------------------------------

            conn.commit()

        except Exception as db_error:

            conn.rollback()
            raise db_error

        finally:

            cur.close()
            conn.close()

        # --------------------------------------------------
        # Return upload response
        # --------------------------------------------------

        return {
            "success": True,
            "message": "PDF uploaded and processed successfully",
            "filename": file.filename,
            "total_pages": len(reader.pages),
            "total_characters": len(full_text),
            "total_chunks": len(document_chunks),
            "inserted_chunks": inserted_count,
            "chunking_strategy": "Pages -> Paragraphs -> Semantic Sections -> Chunks"
        }

    except HTTPException:
        raise

    except Exception as e:

        print("Upload Error:", str(e))

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ==================================================
# ASK QUESTION / RAG ENDPOINT
# ==================================================

@app.post("/ask", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):

    query_text = request.question

    # --------------------------------------------------
    # Validate question
    # --------------------------------------------------

    if not query_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    conn = None
    cur = None

    try:

        # --------------------------------------------------
        # Create embedding for user question
        # --------------------------------------------------

        query_emb = client.models.embed_content(
            model="gemini-embedding-001",
            contents=query_text,
            config={
                "output_dimensionality": 768
            }
        )

        query_vector = query_emb.embeddings[0].values

        vector_str = (
            "["
            + ",".join(map(str, query_vector))
            + "]"
        )

        # --------------------------------------------------
        # PostgreSQL connection
        # --------------------------------------------------

        conn = get_db_connection()
        cur = conn.cursor()

        # --------------------------------------------------
        # Vector similarity search
        # --------------------------------------------------

        cur.execute(
            """
            SELECT
                id,
                title,
                content,
                1 - (embedding <=> %s::vector) AS similarity
            FROM blog_post_pdf
            ORDER BY embedding <=> %s::vector
            LIMIT 3;
            """,
            (vector_str, vector_str)
        )

        results = cur.fetchall()

        # --------------------------------------------------
        # Check search results
        # --------------------------------------------------

        if not results:

            return QuestionResponse(
                question=query_text,
                answer="I could not find relevant information in the document."
            )

        # --------------------------------------------------
        # Build retrieved context
        # --------------------------------------------------

        context = ""

        for id, title, content, similarity in results:

            context += f"""
Document: {title}

Content:
{content}

Similarity: {similarity}

-----------------------------------
"""

        # --------------------------------------------------
        # Create RAG prompt
        # --------------------------------------------------

        prompt = f"""
You are an AI assistant answering questions from a PDF document.

User Question:
{query_text}

Retrieved Document Context:
{context}

Instructions:

1. Answer the user's question using the retrieved context.
2. Do not copy the document word-for-word.
3. Explain the answer naturally in your own words.
4. Keep the answer clear and easy to understand.
5. Do not invent information.
6. If the retrieved context does not contain enough information,
   say that the information is not available in the provided document.

Provide only the final answer.
"""

        # --------------------------------------------------
        # Generate AI answer
        # --------------------------------------------------

        response = client.models.generate_content(
            model="gemini-3.6-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    disable=True
                )
            )
        )

        answer = response.text

        # --------------------------------------------------
        # Return response
        # --------------------------------------------------

        return QuestionResponse(
            question=query_text,
            answer=answer
        )

    except Exception as e:

        print("Question Error:", str(e))

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        if cur:
            cur.close()

        if conn:
            conn.close()


# ==================================================
# Run with:
#
# uvicorn rag-pdf-combined-api:app --reload
#
# ==================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "rag-pdf-combined-api:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
