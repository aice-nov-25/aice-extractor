"""
Simple job extractor using structured output
"""

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from job_models import JobPosting

load_dotenv()


def extract_job_posting(text: str) -> JobPosting:
    """Extract job posting information from text using structured output"""

    # Initialize the LLM
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-preview-04-17", temperature=0)

    # Create structured LLM
    structured_llm = llm.with_structured_output(JobPosting)

    # Create prompt
    prompt = ChatPromptTemplate.from_template(
        """
    Extract job posting information from the following text.

    Focus on identifying:
    - Job title
    - Company name
    - Location
    - Employment type (full-time, part-time, contract, etc.)
    - Brief summary of the role
    - Key requirements
    - Salary range if mentioned

    Text to analyze:
    {text}
    """
    )

    # Create chain and extract
    chain = prompt | structured_llm
    result = chain.invoke({"text": text})

    return result
