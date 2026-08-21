from dotenv import load_dotenv
load_dotenv()  # loads GROQ_API_KEY from .env

from llm.llm_service import LLMService

llm = LLMService()

fake_chunks = [
    {"text": "The study used the CIFAR-10 dataset for image classification experiments.", "page_number": 2},
    {"text": "Results showed 94% accuracy on the test set after 50 epochs.", "page_number": 4},
]

answer = llm.generate_answer("What dataset was used in the study?", fake_chunks)
print(answer)