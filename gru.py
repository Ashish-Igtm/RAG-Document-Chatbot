from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

data = PyPDFLoader("documents/GRU.pdf")
docs = data.load()

template = ChatPromptTemplate.from_messages(
    [("system", "You are a AI that summarizes the text in a human readable format."),
     ("human", "{data}")])

model = ChatMistralAI(
    model_name="mistral-small-2603",
)

prompt = template.format_messages(data = docs[0].page_content)

result = model.invoke(prompt)
print(result.content)