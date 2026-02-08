from typing import Any, Dict
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage

load_dotenv()


def content_to_text(content: Any) -> str:
    """
    Safely convert LangChain message content to a string.
    Handles str | list[str | dict | Any]
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", item)))
            else:
                parts.append(str(item))
        return " ".join(parts)

    return str(content)


class LLMRouter:
    def __init__(self):
        # Pricing per 1K tokens (approximate)
        self.pricing: Dict[str, Dict[str, float]] = {
            "gpt-4o": {"input": 0.0025, "output": 0.01},
            "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
        }

        # Cheap model for classification
        self.classifier = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
        )

        self.classification_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are a query classifier. Classify queries as either 'simple' or 'complex'.

Simple queries:
- Basic facts
- Simple definitions
- Basic math
- Straightforward questions

Complex queries:
- Analysis or reasoning
- Creative tasks
- Multi-step problems
- Open-ended questions
- Code generation or debugging

Respond with ONLY one word: 'simple' or 'complex'""",
                ),
                ("human", "{query}"),
            ]
        )

    def classify_query(self, query: str) -> str:
        response = self.classifier.invoke(
            self.classification_prompt.format_messages(query=query)
        )

        classification = content_to_text(response.content).strip().lower()

        # Safety fallback
        if classification not in {"simple", "complex"}:
            classification = "complex"

        return classification

    def route_query(self, query: str) -> Dict[str, Any]:
        # Step 1: classify
        classification = self.classify_query(query)

        # Step 2: choose model
        model_name = "gpt-4o" if classification == "complex" else "gpt-4o-mini"

        model = ChatOpenAI(
            model=model_name,
            temperature=0.7,
        )

        # Step 3: invoke model
        response = model.invoke([HumanMessage(content=query)])
        response_text = content_to_text(response.content)

        # Step 4: rough token + cost estimate
        input_tokens = int(len(query.split()) * 1.3)
        output_tokens = int(len(response_text.split()) * 1.3)

        input_cost = (input_tokens / 1000) * self.pricing[model_name]["input"]
        output_cost = (output_tokens / 1000) * self.pricing[model_name]["output"]

        return {
            "query": query,
            "classification": classification,
            "model": model_name,
            "response": response_text,
            "tokens": input_tokens + output_tokens,
            "cost": round(input_cost + output_cost, 6),
        }