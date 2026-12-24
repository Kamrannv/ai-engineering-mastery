import dotenv
from sentence_transformers import SentenceTransformer, util

dotenv.load_dotenv()

model = SentenceTransformer(
    'sentence-transformers/all-MiniLM-L6-v2',
    model_kwargs={"use_safetensors": True}
)


def find_closest(query, sentences):
    embeddings = model.encode(sentences)
    query_embedding = model.encode(query)
    closest_index = 0
    closest_score = -1

    for index, vector in enumerate(embeddings):
        similarity = util.cos_sim(vector, query_embedding).item()
        if similarity > closest_score:
            closest_score = similarity
            closest_index = index
    return sentences[closest_index]


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]

    closest_sentence = find_closest("That is a very happy dog", sentences)
    print(f"The closest sentence is: {closest_sentence}")


if __name__ == "__main__":
    main()
