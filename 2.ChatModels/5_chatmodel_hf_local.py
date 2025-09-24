from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
# from dotenv import load_dotenv
# load_dotenv()

# import os 
# os.environ["HF_HOME"]= "D:/huggingface_cache"

llm1 = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation',
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens=100)    
)

model = ChatHuggingFace(llm=llm1)

result =model.invoke("What is the generative ai")
print(result.content)


# this error occure so please install 
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
