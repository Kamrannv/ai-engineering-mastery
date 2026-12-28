import os
import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain.agents import create_agent
# from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import SummarizationMiddleware
import truststore
truststore.inject_into_ssl()

dotenv.load_dotenv()


class CheckPointer:
    def __init__(self):

        self.llm = ChatGroq(model="openai/gpt-oss-20b",
                            temperature=0.5)

        self.agent = create_agent(
            model=self.llm,
            system_prompt='Give short answers',
            tools=[],
            checkpointer=InMemorySaver()
        )

    def chat_loop(self):
        active_session = 'session_1'
        while True:
            user_input = input(
                f"({active_session}) Ask something (type 'q' to terminate or tytpe 'ch' to change session ): "
            ).strip()

            if user_input.lower() == 'q':
                print('good luck')
                break

            if user_input.lower() == 'ch':
                active_session = 'session_2' if active_session == 'session_1' else 'session_1'

            config = {
                'configurable': {
                    'thread_id': active_session,
                }
            }
            response = self.agent.invoke({
                'messages': [HumanMessage(content=user_input)]
            }, config=config)

            print(response['messages'][-1].content)


def main():
    # db_uri = os.environ['DATABASE_URL']

    # with PostgresSaver.from_conn_string(db_uri) as checkpointer:
    #     checkpointer.setup()
    #     agent = Agent(checkpointer)
    #     agent.chat_loop()
    agent = CheckPointer()
    agent.chat_loop()


if __name__ == '__main__':
    main()
