from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
load_dotenv()

model = ChatAnthropic(model= "Claude-3-4-sonnet-20241022")

result= model.invoke("what is the capital of the india")

print(result)