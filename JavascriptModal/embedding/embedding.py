from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def store_pdf_controller():
    print("getting pdf path")
    # locating the pdf
    pdf_path = Path(__file__).parent.parent / "javascript.pdf"

    # loading the pdf 
    loader = PyPDFLoader(file_path=str(pdf_path))

    # loaded document (each page becomes one document object)
    docs = loader.load()

    # splitting the text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=400
    )

    # chunks creation
    chunks = text_splitter.split_documents(docs)

    return { "chunks": chunks[0:10] }


