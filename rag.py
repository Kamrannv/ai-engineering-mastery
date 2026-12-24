from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import truststore
truststore.inject_into_ssl()


model = HuggingFaceEmbeddings(
    model_name='sentence-transformers/all-MiniLM-L6-v2',
    encode_kwargs={'normalize_embeddings': True}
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
    texts = [chunk.page_content for chunk in chunks]
    # 4-text to embedding vector
    print(len(texts))
    vector = model.embed_documents(texts)
    # print(vector[0])
    print(len(vector[3]))


if __name__ == "__main__":
    main()
