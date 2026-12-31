# RAG Pipeline : Data Ingestion -> Vector DB

import os
from langchain_community.document_loaders import PyMuPDFLoader , PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path

# Data Ingestion - read all pdfs
def process_all_pdfs(pdf_directory):
    all_docs = []
    pdf_dir = Path(pdf_directory)

    #Find all pdf files recursively
    pdf_files = list(pdf_dir.glob("**/*.pdf"))
    print(f"Found {len(pdf_files)} PDF files to process")

    for pdf_file in pdf_files:
        print(f"\n Processing : {pdf_file.name}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()

            #Add source info to metadata
            for doc in documents:
                doc.metadata['source_file'] = pdf_file.name
                doc.metadata['file_type'] = 'pdf'

            all_docs.extend(documents)
            print(f"Loaded {len(documents)} pages")
        except Exception as e:
            print(f" Error : {e}")

    print(f"Total Docs Loaded : {len(all_docs)}")
    return all_docs

all_pdf_docs = process_all_pdfs("/Users/vinay/Documents/RAG Systems/data")


#Chunking - Text splitting
def split_documents(documents , chunk_size = 1000 , chunk_overlap = 200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
        length_function = len,
        separators = ["\n\n" , "\n" , " " , ""]
    )
    split_docs = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(split_docs)} chunks")

    if split_docs:
        print(f"Example chunk : ")
        print(f"Content: {split_docs[0].page_content[:200]}...")
        print(f"Metadata : {split_docs[0].metadata}")
    return split_docs

chunks = split_documents(all_pdf_docs)

# Embedding and Vector Store DB
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import uuid
from typing import List, Dict , Any , Tuple
from sklearn.metrics.pairwise import cosine_similarity

class EmbeddingManager:
    # handles doc embedding generation using sentencetransformer
    def __init__(self , model_name : str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()
    def _load_model(self):
        #loads the model
        try:
            print(f"Loading embedding model : {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print(f"Model loaded successfully. Embedding dimension : {self.model.get_embedding_dimension()}")
        except Exception as e:
            print(f"Error loading model {self.model_name} : {e}")
            raise 
    def generate_embeddings(self , texts : List[str]) -> np.ndarray:
        #generate embeddings for a list of texts
        if not self.model:
            raise ValueError("Model not loaded")

        print(f"Generating embeddings for {len(texts)} texts ...")
        embeddings = self.model.encode(texts , show_progress_bar=True)
        print(f"Generated embeddings with shape : {embeddings.shape}")
        return embeddings

#Initialize embedding manager
embedding_manager = EmbeddingManager()


# VectorStore
class VectorStore:
    def __init__(self , collection_name : str = "pdf_doc" , persist_directory : str = "/Users/vinay/Documents/RAG Systems/data/vector_store"):
        #Initialize the vector store
        #collection_name -> name of chromaDB collection
        #persist_directory -> directory to persist the vector store

        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self):
        """Initialize the chromadb client and collection"""
        try:
            # create the persistent chromadb client
            os.makedirs(self.persist_directory , exist_ok = True)
            self.client = chromadb.PersistentClient(path = self.persist_directory)

            # get or create collection
            self.collection = self.client.get_or_create_collection(
                name = self.collection_name,
                metadata = {"description" : "PDF Doc embeddings for RAG"}
            )
            print(f"Vector store initialized. Collection : {self.collection_name}")
            print(f"Existing docs in collection : {self.collection.count()}")

        except Exception as e:
            print(f"Error initializing vector store : {e}")
            raise

    def add_documents(self , documents : List[Any] , embeddings : np.ndarray):
        """Add docs and their embeddings to the vector store"""
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")
        print(f"Adding {len(documents)} documents to vector store ..")

        #prepare data for chroma db
        ids = []
        metadatas = []
        documents_text = []
        embeddings_list = []

        for i , (doc , embedding) in enumerate(zip(documents , embeddings)):
            #Generate Unique ID
            doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)

            #Prepare metadata
            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)

            #Document content
            documents_text.append(doc.page_content)

            #Embedding
            embeddings_list.append(embedding.tolist())

        try:
            self.collection.add(
                ids = ids,
                embeddings = embeddings_list,
                metadatas = metadatas,
                documents = documents_text
            )
            print(f"Successfully added {len(documents)} documents to vector store")
            print(f"Total documents in collection : {self.collection.count()}")
        except Exception as e:
            print(f"Error adding documents to vector store : {e}")
            raise

vector_store = VectorStore()

#Convert the text to embeddings
texts = [doc.page_content for doc in chunks]

#generate embeddings
embeddings = embedding_manager.generate_embeddings(texts)

#store in the vector store
vector_store.add_documents(chunks , embeddings) 

# RAG Retriever Pipeline
class RAGRetriever:
    def __init__(self , vector_store : VectorStore, embedding_manager : EmbeddingManager):
        # initialize the retriever
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self , query : str , top_k : int = 5 , score_threshold : float = 0.0) -> List[Dict[str , Any]]:
        """
        Retriever relevant docs for a query
        query -> the search query
        top_k -> number of top results to return
        score_threshold -> minimum similarity score threshold
        """
        print(f"Retrieving docs for query : '{query}'")
        print(f"Top K : {top_k}, Score_Threshold : {score_threshold}")

        # generate query embedding
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        try:
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k
            )

            #process results
            retrieved_docs = []
            if results['documents']and results['documents'][0]:
                documents = results['documents'][0]
                metadatas = results['metadatas'][0]
                distances = results['distances'][0]
                ids = results['ids'][0]

                for i , (doc_id , document , metadata , distance) in enumerate(zip(ids , documents , metadatas , distances)):
                    # convert distance to similarity score (chromadb uses cosine distance)
                    similarity_score = 1 - distance

                    if similarity_score >= score_threshold:
                        retrieved_docs.append({
                            'id' : doc_id,
                            'content' : document,
                            'metadata' : metadata,
                            'similarity_score' : similarity_score,
                            'distance' : distance,
                            'rank' : i + 1

                        })
                print(f"Retrieved {len(retrieved_docs)} documents (after filtering)")
            else:
                print("No documents found")

            return retrieved_docs

        except Exception as e:
            print(f"Error during retrieval : {e}")
            return []

rag_retriever = RAGRetriever(vector_store , embedding_manager)
results = rag_retriever.retrieve("What is Artificial Intelligence? ")
# Display retrieved documents
for i, doc in enumerate(results):
    print(f"\nDocument {i+1}")
    print("Content:", doc['content'])
    print("Source:", doc['metadata']['source_file'])
    print("Similarity Score:", doc['similarity_score'])

# Retrieval Pipeline - LLM -> Output
# Simple RAG Pipeline with LLM
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

load_dotenv()

# 1. Initialize the Groq LLM (set ur own groq_api_key in environment)
groq_api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model="openai/gpt-oss-120b" , groq_api_key = groq_api_key , temperature=0.1 , max_tokens=1024)

# 2. Simple RAG Function : retrieve context + generate response
def rag_simple(query , retriever , llm , top_k = 3):
    # retrieve the context
    results = retriever.retrieve(query , top_k = top_k)
    context = "\n\n".join(doc['content'] for doc in results) if results else ""
    if not context:
        return "No relevant context found to answer this question"

    #Generate the answer using Groq LLM
    prompt = f"""use the  following context to answer the question concisely.
                Context : {context}
                Question : {query}
                Answer : """
    response = llm.invoke([prompt.format(context=context,query=query)])
    return response.content

answer = rag_simple("What is Artificial Intelligence ? " , rag_retriever , llm)
print(answer)

# Enhanced RAG Pipeline features (Advanced RAG)

def rag_adv(query , retriever , llm , top_k = 5 , min_score = 0.2 , return_context = False):
    """
    RAG Pipeline with extra features:
    - Return answers , sources , confidence score , and optionally full context
    """
    results = retriever.retrieve(query , top_k = top_k , score_threshold = min_score)
    if not results:
        return {'answer' : 'No relevant context found. ' , 'sources' : [] , 'confidence' : 0.0 , 'context' : ''}

    #prepare context and sources
    context = "\n\n".join([doc['content'] for doc in results])
    sources = [{
        'source' : doc['metadata'].get('source_file' , doc['metadata'].get('source' , 'unknown')),
        'page' : doc['metadata'].get('page' , 'unknown'),
        'score' : doc['similarity_score'],
        'preview' : doc['content'][:120] + '...'
    } for doc in results]
    confidence = max([doc['similarity_score'] for doc in results])

    #Generate Answer
    prompt = f""" Use the following context to answer  the question concisely. \nContext : \n{context}\n\nQuestion: {query}\n\nAnswer: """
    response = llm.invoke([prompt.format(context=context , query=query)])
    output = {
        'answer' : response.content,
        'sources' : sources,
        'confidence' : confidence
    }
    if return_context:
        output['context'] = context
    return output

result = rag_adv("What is AI ?", rag_retriever , llm, top_k=3 , min_score=0.1,return_context=True)
print("Answer : ", result['answer'])
print("Sources : ", result['sources'])
print("Confidence : ", result['confidence'])
print("Context Preview : " , result['context'][:300])


 