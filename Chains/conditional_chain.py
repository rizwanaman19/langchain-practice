from langchain_openrouter import ChatOpenRouter
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch , RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

model =  ChatOpenRouter(
    model = "qwen/qwen4-35b-a3b"
)

parser_1 = StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(description="Give the sentiment of the feedback ")

parser_2 = PydanticOutputParser(pydantic_object= Feedback)
 
Prompt_1 = PromptTemplate(
    template= "classify the sentiment of the following feedback text into positive or negative \n {feedback} \n {format_instruction}",
    input_variables=['feedback'],
    partial_variables={'format_instruction' : parser_2.get_format_instructions()}
)

classifier_chain = Prompt_1 | model | parser_2

Prompt_2 = PromptTemplate(
    template = 'Write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)

Prompt_3 = PromptTemplate(
    template = 'Write an appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']

)

# result = classifier_chain.invoke({'feedback': 'this is a terriable smartphone'}).sentiment
# print(classifier_chain.invoke({'feedback': 'this is a terriable smartphone'}))
# ```json
# {"sentiment": "negative"}
# ```
# print(result)

branch_chain = RunnableBranch(
    (lambda x : x.sentiment == 'positive' , Prompt_2 | model | parser_1),
    (lambda x : x.sentiment == 'negative' , Prompt_3 | model | parser_1),
    RunnableLambda(lambda x : "could not find sentiment")
    )

chain = classifier_chain | branch_chain 

print(chain.invoke({'feedback': " I don't like this samrt phone "}))