import warnings
warnings.filterwarnings("ignore")

from langchain_community.document_loaders import PyPDFLoader
data = PyPDFLoader("documents/GRU.pdf")
docs = data.load()
print(docs[14])
