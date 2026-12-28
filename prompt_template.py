import dotenv
import truststore
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

truststore.inject_into_ssl()
dotenv.load_dotenv()


class User(BaseModel):
    name: str = Field(description="User name")
    age: int = Field(description="User age")
    companies: list[str] = Field(
        description="the companies assosiated with the user")
    net_worth: str = Field(description="User net worth")


class StructuredLLM:
    def __init__(self):
        self.llm = ChatGroq(model='openai/gpt-oss-20b', temperature=0.1)

    def chat(self):
        structured_llm = self.llm.with_structured_output(
            User, method='json_schema')
        content = structured_llm.invoke('Elon Reeve Musk (/ˈiːlɒn/ ⓘ EE-lon; born June 28, 1971) is an industrialist. He is the chief executive officer (CEO) and largest shareholder of Tesla and SpaceX and has been the wealthiest person in the world since 2025, briefly becoming the only trillionaire (in terms of US dollars) in June 2026; as of December 2026, Forbes estimates his net worth to be $858.9 billion.')
        print(content)


def main():
    structured = StructuredLLM()
    structured.chat()


if __name__ == '__main__':
    main()
