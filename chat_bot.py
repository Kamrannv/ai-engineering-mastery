from openai.types.chat import ChatCompletionMessageParam
from openai import OpenAI
import os
import dotenv
from transformers import AutoTokenizer
from dataclasses import dataclass, asdict
from typing import Protocol, cast
import time
import json
import truststore
truststore.inject_into_ssl()


dotenv.load_dotenv()

SYSTEM_PROMPT = """You are AbbBot, a helpful assistant.
Introduce yourself only if there are no earlier assistant messages in this conversation.
Answer questions clearly and concisely."""

MAX_INPUT_TOKENS = 100        # per message
MAX_SESSION_TOKENS = 3000     # whole session (soft limit)
MAX_OUTPUT_TOKENS = 4000      # cap per answer -> overrun has a known ceiling
# when trimming messages, keep at least this many tokens in history
MAX_AMOUNT_FOR_SLIDING_WINDOW = 4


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
    input_tokens: int
    output_tokens: int
    iteration: int = 0


@dataclass(frozen=True)
class Usage:
    """Sent once, at the end of a stream: the exact token counts."""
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
            max_tokens=MAX_OUTPUT_TOKENS,
            stream=True,
            stream_options={"include_usage": True},
        )
        text = ""
        input_tokens = output_tokens = 0
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                piece = chunk.choices[0].delta.content
                print(piece, end="", flush=True)
                text += piece
                time.sleep(0.05)
            if chunk.usage:
                input_tokens = chunk.usage.prompt_tokens
                output_tokens = chunk.usage.completion_tokens
        print()
        return Reply(text=text, input_tokens=input_tokens, output_tokens=output_tokens)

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
        self.full_log = list(self.history)
        self.input_tokens = 0
        self.output_tokens = 0
        self.iteration = 0

    @property
    def cost_usd(self) -> float:
        return (self.input_tokens * self.config.input_price_per_m
                + self.output_tokens * self.config.output_price_per_m) / 1_000_000

    def trim_messagges(self, max_number: int = MAX_AMOUNT_FOR_SLIDING_WINDOW) -> None:
        """Trim the message history to fit within the max token limit."""
        system_message = [m for m in self.history if m.role == "system"]
        other_messages = [m for m in self.history if m.role != "system"]
        if len(other_messages) <= max_number:
            return
        trimmed = other_messages[-max_number:]
        self.history = [*system_message, *trimmed]

    def summarize_history(self) -> None:
        if self.iteration % 5 != 0:
            return
        system_messages = [m for m in self.history if m.role == "system"]
        other_messages = [m for m in self.history if m.role != "system"]

        early_messages, last_messages = (
            other_messages[:-4], other_messages[-4:])

        reply = self.llm.complete(self.config.model, [
            Message(
                "system", "Summarize these messages concisely, keeping key facts and decisions."),
            *early_messages,
        ])

        summarized_message = Message(
            "system", f"Summary of earlier conversation: {reply.text}")

        self.history = [*system_messages, summarized_message, *last_messages]
        print('Summarization was successful')

    def ask(self, text: str) -> str:
        self.history.append(Message("user", text))
        try:
            reply = self.llm.complete(self.config.model, self.history)
        except Exception:
            self.history.pop()
            raise

        self.input_tokens += reply.input_tokens
        self.output_tokens += reply.output_tokens

        self.history.append(Message("assistant", reply.text))
        self.full_log += [Message("user", text),
                          Message("assistant", reply.text)]
        # self.trim_messagges()
        self.iteration += 1
        self.summarize_history()
        return reply.text


class ChatCLI:
    """Terminal. input/print YALNIZ buradadır. Adi class: iş görür."""
    # encoding = tiktoken.get_encoding("cl100k_base")
    encoding = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")
    EXIT_COMMANDS = {"q", "quit", "exit"}

    def __init__(self, bot: ChatBot):
        self.bot = bot

    def run(self) -> None:
        while True:

            user_input = input(
                'Ask something (type "q" to exit): ').strip().lower()

            if not user_input:
                continue
            if user_input.lower() in self.EXIT_COMMANDS:
                print("Exiting the chat bot. Goodbye!")
                break

            try:
                token_len = len(self.encoding.encode(user_input))
                total_tokens = self.bot.input_tokens + self.bot.output_tokens
                print(f"Input length: {token_len} tokens")
                print(f"Total token: {total_tokens}")

                if total_tokens > MAX_SESSION_TOKENS:
                    print(f"Total tokens used ({total_tokens}) exceed the limit of "
                          f"{MAX_SESSION_TOKENS}. Please start a new session.")
                    break
                if token_len > MAX_INPUT_TOKENS:
                    print(f"Input is too long ({token_len} tokens). "
                          f"Please limit your input to {MAX_INPUT_TOKENS} tokens.")
                    continue

                self.bot.ask(user_input)

            except Exception as error:
                print(f"Request failed: {error}")
        self.report_usage()

    def report_usage(self) -> None:
        print("\n===== Full conversation =====")
        print(json.dumps([asdict(m)
              for m in self.bot.full_log], indent=2, ensure_ascii=False))
        print(
            f"Input tokens: {self.bot.input_tokens}, Output tokens: {self.bot.output_tokens}, Total tokens: {self.bot.input_tokens + self.bot.output_tokens}")
        print(f"${self.bot.cost_usd:.6f}")


def main() -> None:
    # dotenv.load_dotenv()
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
