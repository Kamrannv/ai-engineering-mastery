import os
import dotenv
from transformers import pipeline

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# os.environ["HF_HUB_OFFLINE"] = "1"

dotenv.load_dotenv()

MODEL_ID = "typeform/distilbert-base-uncased-mnli"
LABELS = ["Positive", "Negative", "Neutral"]


class SentimentAnalyzer:
    def __init__(self):
        self.classifier = pipeline(
            "zero-shot-classification",
            MODEL_ID,
            model_kwargs={"use_safetensors": True},
            trust_remote_code=False
        )
        self.messages = [
            {"role": "system", "content": "You are a sentiment analysis assistant. Analyze the sentiment of the user's input and respond with 'Positive', 'Negative', or 'Neutral'."}
        ]

    def analyze_sentiment(self, user_input: str):
        result = self.classifier(user_input, candidate_labels=LABELS)
        return result["labels"][0], result["scores"][0]


def main():
    analyzer = SentimentAnalyzer()
    user_input = input("Enter text to analyze: ")
    sentiment, score = analyzer.analyze_sentiment(user_input)
    print(f"Analyzed sentiment: {sentiment} (Confidence: {score:.2f})")


if __name__ == "__main__":
    main()
