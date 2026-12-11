from dataclasses import dataclass
from typing import Protocol, cast

import dotenv
import os
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam


SYSTEM_PROMPT = '''In every starrt, just introduce yourself. You are a ABBBot assistant.
                   Your name is AbbBot. You are a large language model trained by OpenAI.
                   You are capable of answering questions and providing information on a wide range of topics.
                   You are designed to assist users in finding the information they need and to provide helpful responses to their queries.'''


@dataclass(frozen=True)
class BotConfig:
    """BotConfig class holds the configuration for the chatbot and contains the model name, base URL, and system prompt."""
    model: str = 'openai/gpt-oss-20b'
    base_url: str = 'https://api.groq.com/openai/v1'
    system_prompt: str = SYSTEM_PROMPT
    input_price_per_m: float = 0.075
    output_price_per_m: float = 0.30


@dataclass(frozen=True)
class Message:
    """Message class represents a message in the chat conversation and contains the role and content of the message."""
    role: str
    content: str


@dataclass(frozen=True)
class Reply:
    """Reply class represents the reply from the chatbot and contains the content of the reply."""
    text: str
    total_tokens: int
    input_tokens: int
    output_tokens: int


class LLMClient(Protocol):
    """LLMClient protocol defines the interface for a language model client and contains the chat method."""

    def complete(self, model: str, messages: list[Message]) -> Reply: ...


class OpenAIClient:
    """OpenAIClient class implements the LLMClient protocol and provides a client for interacting with the OpenAI API."""

    def __init__(self, api_key: str, base_url: str):
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def complete(self, model: str, messages: list[Message]) -> Reply:
        response = self.client.chat.completions.create(
            model=model,
            messages=[self._to_sdk(m) for m in messages],
        )
        response_text = response.choices[0].message.content
        total_tokens = response.usage.total_tokens if response.usage else 0
        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0
        return Reply(text=response_text, total_tokens=total_tokens, input_tokens=input_tokens, output_tokens=output_tokens)

    @staticmethod
    def _to_sdk(message: Message) -> ChatCompletionMessageParam:
        """Bizim Message -> SDK formatı. Çevirmə adapterin işidir, Message-in yox."""
        return cast(ChatCompletionMessageParam, {"role": message.role, "content": message.content})


class ChatBot:
    """ChatBot class represents the chatbot and contains the configuration, messages, and total tokens used."""

    def __init__(self,  llm: LLMClient, config: BotConfig):
        self.llm = llm
        self.config = config
        self.history: list[Message] = [Message("system", config.system_prompt)]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

    @property
    def cost_usd(self) -> float:
        return (self.input_tokens * self.config.input_price_per_m
                + self.output_tokens * self.config.output_price_per_m) / 1_000_000

    def ask(self, text: str) -> str:
        self.history.append(Message("user", text))
        try:
            reply = self.llm.complete(self.config.model, self.history)
        except Exception:
            self.history.pop()
            raise

        self.input_tokens += reply.input_tokens
        self.output_tokens += reply.output_tokens
        self.total_tokens += reply.total_tokens

        self.history.append(Message("assistant", reply.text))
        return reply.text


class ChatCLI:
    """Terminal. input/print YALNIZ buradadır. Adi class: iş görür."""

    EXIT_COMMANDS = {"q", "quit", "exit"}

    def __init__(self, bot: ChatBot):
        self.bot = bot

    def run(self) -> None:
        while True:
            user_input = input('Ask something (type "q" to exit): ').strip()
            if not user_input:
                continue
            if user_input.lower() in self.EXIT_COMMANDS:
                print("Exiting the chat bot. Goodbye!")
                break

            try:
                print(self.bot.ask(user_input))
            except Exception as error:
                print(f"Request failed: {error}")
        self.report_usage()

    def report_usage(self) -> None:
        for message in self.bot.history:
            print(f"{message.role}: {message.content}")
        print(
            f"Input tokens: {self.bot.input_tokens}, Output tokens: {self.bot.output_tokens}, Total tokens: {self.bot.total_tokens}")
        print(f"${self.bot.cost_usd:.6f}")


def main() -> None:
    dotenv.load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("GROQ_API_KEY is not set")

    config = BotConfig()
    llm = OpenAIClient(api_key=api_key, base_url=config.base_url)
    bot = ChatBot(llm=llm, config=config)
    cli = ChatCLI(bot)
    cli.run()


if __name__ == "__main__":
    main()
