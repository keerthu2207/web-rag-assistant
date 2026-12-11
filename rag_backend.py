
from tavily import TavilyClient
from sentence_transformers import SentenceTransformer
import chromadb
from transformers import pipeline

# ==================================
# 1. INITIALIZE MODELS AND DATABASE
# ==================================

tavily_client = TavilyClient()

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

client = chromadb.Client()

collection = client.get_or_create_collection(
    name="web_rag"
)

print("RAG components initialized!")

# ==================================
# 2. LOAD FLAN-T5 MODEL
# ==================================

llm = pipeline(
    "text2text-generation",
    model="google/flan-t5-small"
)

print("FLAN-T5 loaded successfully!")

# ==================================
# 3. CONVERT FOLLOW-UP INTO
#    STANDALONE QUESTION
# ==================================

def reformulate_question(question, conversation_history):

    if not conversation_history:
        return question

    history_text = ""

    for message in conversation_history[-6:]:

        role = message["role"]
        content = message["content"]

        history_text += f"{role}: {content}\n"

    prompt = f"""
    Rewrite the latest question as a standalone question.

    Use the conversation history to understand references
    such as it, they, he, she, this and that.

    Do not answer the question.
    Do not add unrelated information.

    Conversation history:
    {history_text}

    Latest question:
    {question}

    Standalone question:
    """

    response = llm(
        prompt,
        max_new_tokens=80
    )

    standalone_question = response[0]["generated_text"].strip()

    if not standalone_question:
        return question

    return standalone_question


# ==================================
# 4. WEB SEARCH
# ==================================

def search_web(question):

    response = tavily_client.search(
        query=question,
        max_results=5
    )

    print("Search completed!")

    return response


# ==================================
# 5. TEXT CHUNKING
# ==================================

def create_chunks(response):

    chunk_size = 500
    chunks = []

    for result in response["results"]:

        text = result["content"]

        for i in range(0, len(text), chunk_size):

            chunk_text = text[i:i + chunk_size]

            chunks.append({
                "text": chunk_text,
                "title": result["title"],
                "url": result["url"]
            })

    print("Total chunks:", len(chunks))

    return chunks


# ==================================
# 6. EMBEDDING GENERATION
# ==================================

def create_embeddings(chunks):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(texts)

    print("Embeddings created!")
    print("Shape:", embeddings.shape)

    return texts, embeddings


# ==================================
# 7. STORE IN CHROMADB
# ==================================

def store_in_chromadb(chunks, texts, embeddings):

    existing_ids = collection.get()["ids"]

    if existing_ids:
        collection.delete(ids=existing_ids)

    ids = [
        f"web_chunk_{i}"
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[
            {
                "title": chunk["title"],
                "url": chunk["url"]
            }
            for chunk in chunks
        ]
    )

    print("Stored chunks:", collection.count())

    return collection


# ==================================
# 8. COMPLETE SEARCH AND STORAGE
# ==================================

def prepare_rag(question):

    response = search_web(question)

    chunks = create_chunks(response)

    if not chunks:
        raise ValueError("No webpage content was found.")

    texts, embeddings = create_embeddings(chunks)

    store_in_chromadb(chunks, texts, embeddings)

    return collection


# ==================================
# 9. RETRIEVE RELEVANT INFORMATION
# ==================================

def retrieve_information(question):

    question_embedding = embedding_model.encode(question)

    results = collection.query(
        query_embeddings=[
            question_embedding.tolist()
        ],
        n_results=3
    )

    retrieved_chunks = results["documents"][0]
    retrieved_metadata = results["metadatas"][0]

    return retrieved_chunks, retrieved_metadata


# ==================================
# 10. GENERATE ANSWER USING
#     CONVERSATION HISTORY
# ==================================

def generate_answer(
    question,
    retrieved_chunks,
    conversation_history
):

    context = "\n".join(retrieved_chunks)

    history_text = ""

    for message in conversation_history[-6:]:

        role = message["role"]
        content = message["content"]

        history_text += f"{role}: {content}\n"

    prompt = f"""
    You are a helpful question-answering assistant.

    Use the retrieved context to answer the latest question.

    Use conversation history to understand the context
    of the conversation.

    Answer using only the retrieved information.
    If the answer is unavailable in the context,
    say that you could not find enough information.

    Conversation history:
    {history_text}

    Retrieved context:
    {context}

    Latest question:
    {question}

    Answer:
    """

    response = llm(
        prompt,
        max_new_tokens=120
    )

    answer = response[0]["generated_text"]

    return answer


# ==================================
# 11. COMPLETE RAG FUNCTION
# ==================================

def ask_question(question, conversation_history=None):

    if conversation_history is None:
        conversation_history = []

    # Step 1: Understand follow-up question
    standalone_question = reformulate_question(
        question,
        conversation_history
    )

    print("Original question:", question)
    print("Reformulated question:", standalone_question)

    # Step 2: Search web using standalone question
    prepare_rag(standalone_question)

    # Step 3: Retrieve relevant information
    retrieved_chunks, retrieved_metadata = retrieve_information(
        standalone_question
    )

    # Step 4: Generate context-aware answer
    answer = generate_answer(
        question,
        retrieved_chunks,
        conversation_history
    )

    # Step 5: Prepare sources
    sources = []

    for metadata in retrieved_metadata:

        sources.append({
            "title": metadata["title"],
            "url": metadata["url"]
        })

    return {
        "question": question,
        "standalone_question": standalone_question,
        "answer": answer,
        "sources": sources
    }
