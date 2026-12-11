
import streamlit as st

from rag_backend import ask_question

from chat_database import (
    initialize_database,
    create_conversation,
    save_message,
    get_all_conversations,
    get_messages,
    delete_conversation
)


# ==================================
# 1. PAGE CONFIGURATION
# ==================================

st.set_page_config(
    page_title="Web Search RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Web Search RAG Chatbot")


# ==================================
# 2. INITIALIZE DATABASE
# ==================================

initialize_database()


# ==================================
# 3. INITIALIZE SESSION STATE
# ==================================

if "active_conversation_id" not in st.session_state:

    st.session_state.active_conversation_id = None


if "messages" not in st.session_state:

    st.session_state.messages = []


# ==================================
# 4. LOAD A SELECTED CONVERSATION
# ==================================

def open_conversation(conversation_id):

    st.session_state.active_conversation_id = conversation_id

    st.session_state.messages = get_messages(
        conversation_id
    )


# ==================================
# 5. SIDEBAR - CHAT HISTORY
# ==================================

st.sidebar.title("Chat History")


if st.sidebar.button("➕ New Conversation", use_container_width=True):

    st.session_state.active_conversation_id = None

    st.session_state.messages = []

    st.rerun()


conversations = get_all_conversations()

# Group conversations by date
grouped_conversations = {}

for conversation in conversations:

    date = conversation["updated_at"][:10]

    if date not in grouped_conversations:

        grouped_conversations[date] = []

    grouped_conversations[date].append(conversation)


# Display date-wise conversations
for date, chats in grouped_conversations.items():

    st.sidebar.markdown(f"**{date}**")

    for chat in chats:

        if st.sidebar.button(
            chat["title"],
            key=f"chat_{chat['id']}",
            use_container_width=True
        ):

            open_conversation(chat["id"])

            st.rerun()


# ==================================
# 6. DELETE CURRENT CONVERSATION
# ==================================

if st.session_state.active_conversation_id is not None:

    if st.sidebar.button(
        "🗑️ Delete Current Conversation",
        use_container_width=True
    ):

        delete_conversation(
            st.session_state.active_conversation_id
        )

        st.session_state.active_conversation_id = None

        st.session_state.messages = []

        st.rerun()


# ==================================
# 7. DISPLAY CHAT MESSAGES
# ==================================

st.write(
    "Ask questions and receive AI-generated answers "
    "with supporting web sources."
)

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                st.markdown("**Sources:**")

                for source in sources:

                    st.markdown(
                        f"- [{source['title']}]({source['url']})"
                    )


# ==================================
# 8. USER INPUT
# ==================================

question = st.chat_input("Enter your question...")


if question:

    # Create a new conversation if necessary
    if st.session_state.active_conversation_id is None:

        conversation_id = create_conversation(question)

        st.session_state.active_conversation_id = conversation_id

    else:

        conversation_id = st.session_state.active_conversation_id


    # Save user question in SQLite
    save_message(
        conversation_id,
        "user",
        question
    )

    # Add question to current session
    st.session_state.messages.append({
        "role": "user",
        "content": question,
        "sources": []
    })


    with st.chat_message("user"):

        st.markdown(question)


    # ==================================
    # 9. RUN RAG WITH CONVERSATION MEMORY
    # ==================================

    with st.chat_message("assistant"):

        with st.spinner(
            "Understanding conversation and searching the web..."
        ):

            try:

                # Previous messages provide context
                conversation_history = [
                    {
                        "role": message["role"],
                        "content": message["content"]
                    }
                    for message in st.session_state.messages[:-1]
                ]


                # Call existing RAG backend
                result = ask_question(
                    question,
                    conversation_history
                )

                answer = result["answer"]

                sources = result["sources"]


                # Display answer
                st.markdown(answer)


                # Display sources
                if sources:

                    st.markdown("**Sources:**")

                    for source in sources:

                        st.markdown(
                            f"- [{source['title']}]({source['url']})"
                        )


                # Save assistant answer in SQLite
                save_message(
                    conversation_id,
                    "assistant",
                    answer,
                    sources
                )


                # Update current session
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })


            except Exception as e:

                error_message = f"An error occurred: {e}"

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })
