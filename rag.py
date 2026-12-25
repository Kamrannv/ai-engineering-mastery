import hashlib
import os
import sys

import dotenv
import truststore
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI, OpenAIError
from pypdf import PdfReader

truststore.inject_into_ssl()
dotenv.load_dotenv()

# ---------- Config ----------

PDF_FILE = 'internal_control.pdf'
CHUNK_SIZE = 220
CHUNK_OVERLAP = 30
TOP_K = 5
MAX_DISTANCE = 0.6  # cosine distance: kiçik = daha yaxın. Öz suallarınla ölçüb seç
DEBUG = True        # tapılan chunk-ları və məsafələri göstərir
NO_ANSWER = "I don't have enough information to answer this question."

# ---------- Clients ----------

client = OpenAI(
    api_key=os.environ['GROQ_API_KEY'],
    base_url='https://api.groq.com/openai/v1',
    timeout=30,
    max_retries=2,
)

embeddings = HuggingFaceEmbeddings(
    model_name='sentence-transformers/all-MiniLM-L6-v2',
    encode_kwargs={'normalize_embeddings': True},
)

vector_store = Chroma(
    collection_name='bank_data',
    embedding_function=embeddings,
    persist_directory='./chroma',
    collection_metadata={'hnsw:space': 'cosine'},
)


# ---------- Ingestion: PDF -> chunk -> embedding -> Chroma ----------

def read_pdf_file(file_name):
    reader = PdfReader(file_name)
    return [
        Document(
            page_content=page.extract_text() or '',
            metadata={'source': file_name, 'page': i},
        )
        for i, page in enumerate(reader.pages, start=1)
    ]


def generate_ids(chunks):
    return [
        hashlib.md5(
            f"{c.metadata['source']}|{c.metadata['page']}|{i}|{c.page_content}".encode()
        ).hexdigest()
        for i, c in enumerate(chunks)
    ]


def ingest(file_name):
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(read_pdf_file(file_name))
    if not chunks:
        raise ValueError(
            f'{file_name}: mətn tapılmadı (skan edilmiş PDF ola bilər)')

    vector_store.reset_collection()  # köhnə chunk-lar qalmasın
    vector_store.add_documents(chunks, ids=generate_ids(chunks))
    print(f'{len(chunks)} chunk indeksləndi')


def is_empty():
    return not vector_store.get(limit=1)['ids']


# ---------- Query: sual -> retrieve -> context -> LLM ----------

def retrieve(query, k=TOP_K):
    results = vector_store.similarity_search_with_score(query, k=k)
    if DEBUG:
        for doc, dist in results:
            mark = 'OK ' if dist <= MAX_DISTANCE else 'cut'
            preview = doc.page_content[:80].replace('\n', ' ')
            print(f"  [{mark}] {dist:.3f} | p.{doc.metadata['page']} | {preview}")
    return [(doc, dist) for doc, dist in results if dist <= MAX_DISTANCE]


def build_context(results):
    return '\n\n---\n\n'.join(
        f"[Source {i} | Page {doc.metadata.get('page', '?')}]\n{doc.page_content}"
        for i, (doc, _) in enumerate(results, start=1)
    )


def llm(query, context):
    system_prompt = f"""You are a banking information assistant. Answer the user's question using ONLY the provided source documents below.

Rules you must follow:

1. Base your answer ONLY on the provided sources. Do not use outside knowledge.
2. If the sources don't contain enough information to answer, say exactly:
"{NO_ANSWER}"
3. Cite sources using [Source N] notation whenever you use information from them.
4. If sources contradict each other, mention the contradiction.
5. Be concise. Answer in 3-5 sentences unless the question requires more detail.
6. Never speculate or make assumptions beyond what the sources say.

Sources:

{context}"""

    response = client.chat.completions.create(
        model='openai/gpt-oss-20b',
        temperature=0,
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': query},
        ],
    )
    return response.choices[0].message.content


def answer(query):
    results = retrieve(query)
    if not results:
        return NO_ANSWER
    return llm(query, build_context(results))


# ---------- CLI ----------

def chat():
    while True:
        user_input = input('\nAsk something (type "q" to exit): ').strip()
        if user_input.lower() == 'q':
            print('Good luck')
            break
        if not user_input:
            continue
        try:
            print(answer(user_input))
        except OpenAIError as e:
            print(f'LLM xətası: {e}')


def main():
    if '--reindex' in sys.argv or is_empty():
        ingest(PDF_FILE)
    chat()


if __name__ == '__main__':
    main()
