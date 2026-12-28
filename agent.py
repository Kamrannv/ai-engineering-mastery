import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
import truststore
truststore.inject_into_ssl()

dotenv.load_dotenv()

search_tool = TavilySearch(max_results=1)


def get_weather(city: str) -> dict:
    '''get the current weather of city.
    Arg:
        city: the name of the city 
    '''
    print('Tool called')
    return {'city': city, 'weather': 'sunny, 22 C'}


class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model='openai/gpt-oss-20b',
            temperature=0.5
        )
        self.messages = [
            SystemMessage(
                'Give short answer, use the provided tools when its needed')
        ]

        self.agent = create_agent(
            model=self.llm,
            tools=[get_weather, search_tool]
        )

    def chat_loop(self):
        while True:
            user_input = input(
                'Ask something (type "q" to exit): ').strip().lower()

            if user_input == 'q':
                print("Good luck")
                break

            self.messages.append(HumanMessage(user_input))
            response = self.agent.invoke({'messages': self.messages})
            self.messages.append(response['messages'][-1])
            print(response['messages'][-1].content)


def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == "__main__":
    main()
