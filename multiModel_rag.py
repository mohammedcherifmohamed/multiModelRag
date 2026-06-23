import json
from typing import List
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title

from langchain_core.documents import Document
from langchain_ollama import OllamaLLM , OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv


load_dotenv()

#   Extract elements from pdf using  usnstructured
def partition_document(file_path:str):
    print(f"Partitioning Document: {file_path}")
    
    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res",
        infer_table_structure=True,
        extractimage_block_types=["Image"],
        extract_image_block_to_payload=True # extract image to base64 
    )
    
    print(f"Extracted {len(elements)} elements")
    return elements

# create intelegent chunks using title-based strategy
def create_chunks_by_titleElement(elements):
    print("creating smart chunks...")
    
    chunks = chunk_by_title(
        elements,
        max_characters=3000,
        new_after_n_chars=2400,
        combine_text_under_n_chars=500
    )
    print(f"created {len(chunks)} chunks")
    return chunks


#  ___________  TESTING ___________


file_path = "./docs/chapter1.pdf"
elements = partition_document(file_path)

print(f"Found : {len(elements)} element")
# print(elements)

tables = [element for element in elements if element.category == 'Table']
print(f"Found {len(tables)} tables")

# print(tables[0].to_dict())



chunks = create_chunks_by_titleElement(elements)
print(chunks)