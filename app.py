import streamlit as st
from dotenv import load_dotenv

from main import (
    index_document,
    retrieve_context,
    format_context,
    build_chain,
    format_sources,
)


load_dotenv()


DEFAULT_FILE = "docs/manual.pdf"
DEFAULT_TOP_K = 3


@st.cache_resource
def load_rag_engine(file_path: str, reindex: bool = False):
    """
    Carga o crea el vectorstore.

    Streamlit rerunnea el script en cada interacción.
    Usamos cache_resource para no reconstruir Chroma en cada cambio visual.
    """
    return index_document(
        file_path=file_path,
        reindex=reindex,
    )


@st.cache_resource
def load_chain():
    """
    Carga la chain de LangChain una sola vez.
    """
    return build_chain()


def answer_with_sources(question: str, file_path: str, top_k: int, reindex: bool = False):
    """
    Ejecuta el flujo RAG para la interfaz:

    1. Carga Chroma.
    2. Recupera chunks relevantes.
    3. Construye contexto.
    4. Llama al modelo.
    5. Devuelve respuesta y fuentes.
    """
    vectorstore = load_rag_engine(
        file_path=file_path,
        reindex=reindex,
    )

    retrieved_docs = retrieve_context(
        vectorstore=vectorstore,
        question=question,
        top_k=top_k,
    )

    context = format_context(retrieved_docs)

    chain = load_chain()

    answer = chain.invoke(
        {
            "context": context,
            "question": question,
        }
    )

    sources = format_sources(retrieved_docs)

    return answer, sources, retrieved_docs


st.set_page_config(
    page_title="Mini RAG",
    layout="centered",
)

st.title("Mini RAG con LangChain, Chroma y Ollama")

st.write(
    "Haz una pregunta sobre el documento indexado. "
    "El sistema recuperará contexto desde Chroma y responderá con fuentes."
)

with st.sidebar:
    st.header("Configuración")

    file_path = st.text_input(
        "Documento",
        value=DEFAULT_FILE,
        help="Ruta local del archivo .txt o .pdf",
    )

    top_k = st.number_input(
        "Cantidad de fragmentos a recuperar",
        min_value=1,
        max_value=10,
        value=DEFAULT_TOP_K,
        step=1,
    )

    reindex = st.button("Reindexar documento")

    st.caption(
        "Usa reindexar cuando cambies el PDF, el TXT, el chunking o el modelo de embeddings."
    )


question = st.text_area(
    "Pregunta",
    placeholder="Ejemplo: ¿Qué pasa si un PDF es escaneado?",
    height=100,
)

send = st.button("Enviar pregunta", type="primary")

if send:
    if not question.strip():
        st.warning("Escribe una pregunta antes de enviar.")
    else:
        with st.spinner("Buscando contexto y generando respuesta..."):
            try:
                answer, sources, retrieved_docs = answer_with_sources(
                    question=question,
                    file_path=file_path,
                    top_k=int(top_k),
                    reindex=reindex,
                )

                st.subheader("Respuesta")
                st.write(answer)

                st.subheader("Fuentes recuperadas")
                st.markdown(sources)

                with st.expander("Ver fragmentos recuperados"):
                    for doc in retrieved_docs:
                        chunk_id = doc.metadata.get("chunk_id", "sin_id")
                        filename = doc.metadata.get("filename", "documento_desconocido")
                        page_number = doc.metadata.get("page_number")
                        distance = doc.metadata.get("distance", 0)
                        similarity = doc.metadata.get("similarity", 0)

                        if page_number is not None:
                            source_label = f"{filename}, página {page_number}, fragmento {chunk_id}"
                        else:
                            source_label = f"{filename}, fragmento {chunk_id}"

                        st.markdown(f"**{source_label}**")
                        st.caption(
                            f"Similitud: {similarity:.4f} | Distancia: {distance:.4f}"
                        )
                        st.write(doc.page_content)
                        st.divider()

            except Exception as error:
                st.error("Ocurrió un error ejecutando el RAG.")
                st.exception(error)