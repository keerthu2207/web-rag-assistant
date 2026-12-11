
import sqlite3
import json
from pathlib import Path
from datetime import datetime


# Database file will be created beside this Python file
DB_PATH = Path(__file__).with_name("chat_history.db")


# ==================================
# 1. DATABASE CONNECTION
# ==================================

def get_connection():

    connection = sqlite3.connect(DB_PATH)

    connection.row_factory = sqlite3.Row

    return connection


# ==================================
# 2. CREATE DATABASE TABLES
# ==================================

def initialize_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                title TEXT NOT NULL,

                created_at TEXT NOT NULL,

                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS messages (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                conversation_id INTEGER NOT NULL,

                role TEXT NOT NULL,

                content TEXT NOT NULL,

                sources TEXT,

                created_at TEXT NOT NULL,

                FOREIGN KEY (conversation_id)
                REFERENCES conversations(id)
                ON DELETE CASCADE
            )
        """)


# ==================================
# 3. CREATE NEW CONVERSATION
# ==================================

def create_conversation(title):

    current_time = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    with get_connection() as connection:

        cursor = connection.execute(
            """
            INSERT INTO conversations
            (title, created_at, updated_at)
            VALUES (?, ?, ?)
            """,
            (title[:60], current_time, current_time)
        )

        return cursor.lastrowid


# ==================================
# 4. SAVE MESSAGE
# ==================================

def save_message(
    conversation_id,
    role,
    content,
    sources=None
):

    current_time = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    sources_json = json.dumps(sources or [])

    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO messages
            (
                conversation_id,
                role,
                content,
                sources,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                role,
                content,
                sources_json,
                current_time
            )
        )

        connection.execute(
            """
            UPDATE conversations
            SET updated_at = ?
            WHERE id = ?
            """,
            (current_time, conversation_id)
        )


# ==================================
# 5. GET ALL CONVERSATIONS
# ==================================

def get_all_conversations():

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT *
            FROM conversations
            ORDER BY updated_at DESC
            """
        ).fetchall()

        return [dict(row) for row in rows]


# ==================================
# 6. GET MESSAGES OF A CONVERSATION
# ==================================

def get_messages(conversation_id):

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT *
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,)
        ).fetchall()

        messages = []

        for row in rows:

            message = dict(row)

            message["sources"] = json.loads(
                message["sources"] or "[]"
            )

            messages.append(message)

        return messages


# ==================================
# 7. DELETE A CONVERSATION
# ==================================

def delete_conversation(conversation_id):

    with get_connection() as connection:

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        connection.execute(
            """
            DELETE FROM conversations
            WHERE id = ?
            """,
            (conversation_id,)
        )
