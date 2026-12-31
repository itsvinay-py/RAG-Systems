"""# Data Ingestion

# Document Structure
from langchain_core.documents import Document

doc = Document(
    page_content = "This is text that i am using to create RAG",
    metadata ={
        "source" : "file.txt",
        "pages" : 10,
        "author" : "vinay",
        "data_created" : "30-12-2026"
    }  
)

print(doc)"""

# Create a simple text file
import os
os.makedirs("/Users/vinay/Documents/RAG Systems/data/text_files",exist_ok=True)

sample_text = {
    "/Users/vinay/Documents/RAG Systems/data/text_files/python_intro.txt": """
        Python is an interpreted, dynamically typed language that uses indentation instead of braces to define code blocks. ⁠

        Syntax: Comments start with #; strings use single or double quotes; no semicolons required at line ends.
        Core types: Integers, floats, strings, lists, tuples, dictionaries, and sets — type declarations are not needed. ⁠
        Code blocks: Indentation (4 spaces per PEP 8) defines scope; un-indenting ends a block. ⁠
"""
}

"""for filepath , content in sample_text.items():
    with open(filepath , "w" , encoding = "utf-8") as f:
        f.write(content)
print("Sample text file created sucessfully")
"""
 
#warning
"""import warnings
warnings.filterwarnings("ignore" , category=DeprecationWarning)

#Text Loader
from langchain_community.document_loaders import TextLoader
loader = TextLoader("/Users/vinay/Documents/RAG Systems/data/text_files/python_intro.txt" , encoding = "utf-8")
docs = loader.load()
print(docs)
print(docs[0].page_content)
print(docs[0].metadata)"""

import warnings

warnings.filterwarnings("ignore" , category=DeprecationWarning)

"""
#Directory Loader
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import DirectoryLoader
dir_loader = DirectoryLoader(
    "/Users/vinay/Documents/RAG Systems/data/text_files",
    glob = "**/*.txt", ##pattern to match the files
    loader_cls = TextLoader, ##LOADER CLASS TO USE
    loader_kwargs={'encoding' : 'utf-8'},
    show_progress=True
)
dir_docs = dir_loader.load()
print(dir_docs)
print("Content : " , dir_docs[0].page_content)
print("Metadata : " ,dir_docs[0].metadata)
"""

"""from langchain_community.document_loaders import PyPDFLoader , PyMuPDFLoader , DirectoryLoader

dirpdf_loader = DirectoryLoader(
    "/Users/vinay/Documents/RAG Systems/data/pdf_files",
    glob = "**/*.pdf", 
    loader_cls=PyMuPDFLoader,
    show_progress=False
)
dirpdf_docs = dirpdf_loader.load()
if dirpdf_docs:
    print(dirpdf_docs)
    print("Content : " , dirpdf_docs[0].page_content)
    print("Metadata : " , dirpdf_docs[0].metadata)
"""

