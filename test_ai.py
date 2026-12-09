from config import chat_model


if __name__ == "__main__":
    response = chat_model.invoke("Reply with exactly: CampusMate AI is connected.")
    print(response.content)
