import hashlib

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import truststore
truststore.inject_into_ssl()


model = HuggingFaceEmbeddings(
    model_name='sentence-transformers/all-MiniLM-L6-v2',
    encode_kwargs={'normalize_embeddings': True}
)

vectorStore = Chroma(
    collection_name='bank_data',
    embedding_function=model,
    persist_directory='./chroma',
    collection_metadata={'hnsw:space': 'cosine'}
)


def read_pdf_file(file_name):
    docs = []

    reader = PdfReader(file_name)
    for i, page in enumerate(reader.pages):
        doc = Document(page_content=page.extract_text() or '',
                       metadata={'source': file_name, 'page': i + 1})
        docs.append(doc)
    # print(f"read_pdf_file result: {docs}")
    return docs


def generate_Ids(docs):
    return [
        hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs
    ]


def main():
   #  1 - pdf to doc
    docs = read_pdf_file('internal_control.pdf')
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110,
        chunk_overlap=10
    )
    # 2- docyment to chunks (too small docs)
    chunks = splitter.split_documents(docs)
    # 3- chunk to text str(because model accepts only text)

    ids = generate_Ids(chunks)
    vectorStore.add_documents(chunks, ids=ids)

    while True:
        user_input = input(
            'Ask something (type "q" to exit): ').strip().lower()
        if user_input == 'q':
            print("Good luck")
            break
        retrieved_chunks = vectorStore.similarity_search_with_score(
            user_input, k=3)
        for i, chunk in enumerate(retrieved_chunks):
            print(f"---- chunk {i} ---\n")
            print(f"Score: {chunk[1]:.3f} ---\n")
            print(f"Metadata source: {chunk[0].metadata['source']} ---\n")
            print(f"Metadata page: {chunk[0].metadata['page']} ---\n")
            print(f"---- Data: {chunk[0].page_content[:200]} ---\n")
    # alldocs = vectorStore.get()
    # print(f"Vector:: {len(alldocs['documents'])}")
    # print(f"Vector Item:: {alldocs['documents'][0]}")
    # texts = [chunk.page_content for chunk in chunks]
    # # 4-text to embedding vector
    # print(len(texts))
    # vector = model.embed_documents(texts)
    # # print(vector[0])
    # print(len(vector[3]))


if __name__ == "__main__":
    main()
