import warnings
warnings.filterwarnings("ignore")

from langchain_community.document_loaders import TextLoader
data = TextLoader("documents/notes.txt", encoding="utf8")
docs = data.load()
print(docs[0].page_content)