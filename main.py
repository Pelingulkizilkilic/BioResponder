from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.chat_history import (
    BaseChatMessageHistory,
    InMemoryChatMessageHistory,
)
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

model = ChatOpenAI(model="gpt-3.5-turbo")

# Saklayacağımız bilgiler (bio)
user_bio = """
I am a third-year Computer Engineering student with a strong interest in AI. 
Currently, I am doing my first internship and eager to apply my knowledge in artificial intelligence 
and machine learning. I am particularly interested in working with large language models (LLMs) and generative AI. 
I have a strong foundation in Python programming and machine learning algorithms, 
and I am learning advanced topics in AI. I am proficient in English at a B2 level and aiming to improve further, 
especially for technical contexts. My goal is to work in the generative AI field after gaining more experience with machine learning.
"""

store = {}


# Geçmişi saklama fonksiyonu
def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


# Prompt şablonu
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. You know the following information about the user:\n" + user_bio,
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

chain = prompt | model
config = {"configurable": {"session_id": "firstChat"}}
with_message_history = RunnableWithMessageHistory(chain, get_session_history)

if __name__ == "__main__":
    while True:
        user_input = input("Ask me something about Pelin ")

        # Kullanıcıdan gelen girdi ile işlem yapma
        response = with_message_history.invoke(
            [HumanMessage(content=user_input)],
            config=config,
        )

        # Modelin verdiği yanıtı yazdırma
        print(response.content)
