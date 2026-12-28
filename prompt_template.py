import dotenv
import truststore
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

truststore.inject_into_ssl()
dotenv.load_dotenv()

# Modelə göstərdiyimiz nümunələr (few-shot): cavab <<<...>>> formatında olsun
EXAMPLES = [
    HumanMessage('I am tired'),
    AIMessage('<<<Ich bin müde>>>'),
    HumanMessage('I hate you'),
    AIMessage('<<<Ich hasse dich>>>'),
]


class Translator:
    def __init__(self):
        llm = ChatGroq(model='openai/gpt-oss-20b', temperature=0)
        prompt = ChatPromptTemplate.from_messages([
            ('system', 'You are a translator from {origin} to {to}.'),
            # EXAMPLES siyahısı bura daxil olur
            MessagesPlaceholder('history'),
            ('human', '{input}'),
        ])
        self.chain = prompt | llm

    def translate(self, text, origin='English', to='German'):
        result = self.chain.invoke({
            'origin': origin,
            'to': to,
            'history': EXAMPLES,
            'input': text,
        })
        return result.content


def main():
    translator = Translator()
    print(translator.translate('I love you'))


if __name__ == '__main__':
    main()
