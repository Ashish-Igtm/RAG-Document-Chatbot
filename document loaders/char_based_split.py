import warnings
warnings.filterwarnings("ignore")

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator="",
    chunk_size = 10,
    chunk_overlap = 1
)

data = TextLoader("documents/text.txt", encoding="utf8")
docs = data.load()

chunks = splitter.split_documents(docs)

print(len(chunks))

