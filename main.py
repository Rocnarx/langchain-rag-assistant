import argparse
import os
import shutil
from pathlib import Path
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings


def load_documents(file_path: str) -> List[Document]:
    """
    Carga documentos desde .txt o .pdf usando LangChain.

    Metadata importante:
    - filename: nombre del archivo
    - source: ruta del archivo
    - file_type: .txt o .pdf
    - page_number: número de página visible para humanos, solo en PDF
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo: {file_path}")

    extension = path.suffix.lower()

    if extension == ".txt":
        loader = TextLoader(
            str(path),
            encoding="utf-8",
        )

    elif extension == ".pdf":
        loader = PyPDFLoader(
            str(path),
        )

    else:
        raise ValueError(
            f"Formato no soportado: {extension}. Usa archivos .txt o .pdf."
        )

    documents = loader.load()

    for index, document in enumerate(documents, start=1):
        document.metadata["source"] = str(path)
        document.metadata["filename"] = path.name
        document.metadata["file_type"] = extension

        if extension == ".pdf":
            # PyPDFLoader suele traer metadata["page"] empezando desde 0.
            # Creamos page_number empezando desde 1 para mostrarlo al usuario.
            page_index = document.metadata.get("page", index - 1)
            document.metadata["page_number"] = int(page_index) + 1
        else:
            document.metadata["page_number"] = None

    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Divide documentos en chunks usando LangChain.

    Los chunks conservan la metadata del documento original:
    filename, source, file_type, page_number, etc.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_id"] = index

    return chunks


def get_embeddings_model() -> OllamaEmbeddings:
    """
    Crea el modelo de embeddings usando Ollama.
    """
    embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

    return OllamaEmbeddings(
        model=embedding_model,
    )


def get_llm() -> ChatOllama:
    """
    Crea el modelo generador usando Ollama.
    """
    model = os.getenv("OLLAMA_MODEL", "llama3.2")

    return ChatOllama(
        model=model,
        temperature=0,
        num_predict=200,
    )


def get_vectorstore() -> Chroma:
    """
    Abre o crea el vector store local de Chroma.

    Chroma usa persist_directory para guardar la base vectorial en disco.
    """
    chroma_path = os.getenv("CHROMA_PATH", "chroma_langchain_db")
    collection_name = os.getenv("CHROMA_COLLECTION", "rag_langchain_chunks")

    embeddings = get_embeddings_model()

    return Chroma(
        collection_name=collection_name,
        persist_directory=chroma_path,
        embedding_function=embeddings,
    )


def reset_vectorstore() -> None:
    """
    Borra la carpeta local de Chroma.

    Útil cuando cambias:
    - el archivo .txt
    - el chunking
    - el modelo de embeddings
    """
    chroma_path = os.getenv("CHROMA_PATH", "chroma_langchain_db")

    if Path(chroma_path).exists():
        shutil.rmtree(chroma_path)


def index_document(file_path: str, reindex: bool = False) -> Chroma:
    """
    Indexa el documento en Chroma si la base está vacía o si usamos --reindex.

    Si Chroma ya tiene chunks guardados, no recalcula embeddings.
    """
    if reindex:
        reset_vectorstore()

    vectorstore = get_vectorstore()

    existing_count = vectorstore._collection.count()

    if existing_count > 0 and not reindex:
        print(f"Chroma ya tiene {existing_count} chunks indexados. No recalculo embeddings.")
        return vectorstore

    print("Cargando documento...")
    documents = load_documents(file_path)

    print(f"Documentos cargados: {len(documents)}")

    print("Dividiendo documento en chunks...")
    chunks = split_documents(documents)

    print(f"Indexando {len(chunks)} chunks en Chroma...")
    vectorstore.add_documents(chunks)

    print("Indexación completada.")

    return vectorstore


def retrieve_context(
    vectorstore: Chroma,
    question: str,
    top_k: int = 3,
) -> List[Document]:
    """
    Recupera los chunks más similares usando Chroma.

    similarity_search_with_score devuelve pares:
    (documento, score)

    En Chroma, ese score suele representar distancia.
    Menor distancia normalmente significa mayor similitud.
    """
    results = vectorstore.similarity_search_with_score(
        query=question,
        k=top_k,
    )

    retrieved_docs = []

    for doc, score in results:
        doc.metadata["distance"] = score
        doc.metadata["similarity"] = 1 - score
        retrieved_docs.append(doc)

    return retrieved_docs


def format_context(documents: List[Document]) -> str:
    """
    Convierte los chunks recuperados en texto para el prompt.

    Incluimos la fuente dentro del contexto para que el modelo tenga esa información,
    pero las fuentes finales las imprimirá Python de forma segura.
    """
    context_blocks = []

    for doc in documents:
        chunk_id = doc.metadata.get("chunk_id", "sin_id")
        similarity = doc.metadata.get("similarity", 0)
        source = format_source(doc)

        context_blocks.append(
            f"[Fragmento {chunk_id} | similitud={similarity:.4f} | fuente={source}]\n"
            f"{doc.page_content}"
        )

    return "\n\n".join(context_blocks)

def format_source(doc: Document) -> str:
    """
    Convierte la metadata de un Document en una fuente legible.
    """
    filename = doc.metadata.get("filename", "documento_desconocido")
    file_type = doc.metadata.get("file_type", "")
    chunk_id = doc.metadata.get("chunk_id", "sin_id")
    page_number = doc.metadata.get("page_number")

    if file_type == ".pdf" and page_number is not None:
        return f"{filename}, página {page_number}, fragmento {chunk_id}"

    return f"{filename}, fragmento {chunk_id}"

def format_sources(documents: List[Document]) -> str:
    """
    Genera una lista de fuentes únicas a partir de los documentos recuperados.
    """
    seen = set()
    sources = []

    for doc in documents:
        source = format_source(doc)

        if source not in seen:
            seen.add(source)
            sources.append(source)

    return "\n".join(f"- {source}" for source in sources)

def build_chain():
    """
    Construye una cadena simple de LangChain:

    prompt → modelo → texto de salida
    """
    prompt = ChatPromptTemplate.from_template(
        """
Eres un asistente de preguntas y respuestas basado en documentos.

Debes responder usando el CONTEXTO proporcionado.

Instrucciones:
- Responde en español.
- Usa solamente información que aparezca en el CONTEXTO.
- Si el CONTEXTO contiene una frase que responde la pregunta, úsala.
- Puedes reformular la respuesta con buena gramática, pero sin agregar datos externos.
- No menciones IDs de fragmentos, páginas ni nombres de archivos en la respuesta.
- Las fuentes serán agregadas por el sistema después de tu respuesta.
- Solo responde "No encontré esa información en el documento." si el CONTEXTO realmente no contiene información relacionada con la pregunta.

CONTEXTO:
{context}

PREGUNTA:
{question}

RESPUESTA:
""".strip()
    )

    llm = get_llm()

    chain = prompt | llm | StrOutputParser()

    return chain


def answer_question(
    vectorstore: Chroma,
    question: str,
    top_k: int = 3,
    show_context: bool = False,
) -> None:
    """
    Ejecuta el flujo RAG:

    1. Recuperar documentos desde Chroma.
    2. Formatear contexto.
    3. Pasar contexto + pregunta al modelo.
    4. Imprimir respuesta.
    5. Imprimir fuentes desde metadata.
    """
    retrieved_docs = retrieve_context(
        vectorstore=vectorstore,
        question=question,
        top_k=top_k,
    )

    if show_context:
        print("\n=== FRAGMENTOS RECUPERADOS DESDE CHROMA ===\n")

        for doc in retrieved_docs:
            chunk_id = doc.metadata.get("chunk_id", "sin_id")
            distance = doc.metadata.get("distance", 0)
            similarity = doc.metadata.get("similarity", 0)
            source = format_source(doc)

            print(
                f"Fragmento {chunk_id} | "
                f"similitud={similarity:.4f} | "
                f"distancia={distance:.4f}"
            )
            print(f"Fuente: {source}")
            print(doc.page_content)
            print("-" * 60)

    context = format_context(retrieved_docs)

    chain = build_chain()

    answer = chain.invoke(
        {
            "context": context,
            "question": question,
        }
    )

    sources_text = format_sources(retrieved_docs)

    print("\n=== RESPUESTA ===\n")
    print(answer)

    print("\n=== FUENTES ===\n")
    print(sources_text)


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="RAG simple con LangChain, Chroma y Ollama"
    )

    parser.add_argument(
        "--file",
        default="docs/base.txt",
        help="Ruta del archivo .txt",
    )

    parser.add_argument(
        "--question",
        required=True,
        help="Pregunta del usuario",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Cantidad de chunks a recuperar",
    )

    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Muestra los chunks recuperados",
    )

    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Borra y vuelve a crear la base vectorial",
    )

    args = parser.parse_args()

    vectorstore = index_document(
        file_path=args.file,
        reindex=args.reindex,
    )

    answer_question(
        vectorstore=vectorstore,
        question=args.question,
        top_k=args.top_k,
        show_context=args.show_context,
    )


if __name__ == "__main__":
    main()