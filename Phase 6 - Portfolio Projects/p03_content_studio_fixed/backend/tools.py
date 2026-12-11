import json
import re
from typing import Type
from pydantic import BaseModel, Field
from crewai.tools import BaseTool

class WordCountInput(BaseModel):
    text: str = Field(description="Text to analyse")

class WordCountTool(BaseTool):
    name: str = "Word and Readability Analyser"
    description: str = "Count words, sentences and estimated reading time."
    args_schema: Type[BaseModel] = WordCountInput

    def _run(self, text: str) -> str:
        words = len(text.split())
        sentences = max(1, len(re.findall(r'[.!?]+', text)))
        avg = round(words / sentences, 1)
        return json.dumps(dict(word_count=words, sentence_count=sentences,
            paragraph_count=len([p for p in text.split('\n\n') if p.strip()]),
            avg_words_per_sentence=avg, estimated_read_time_min=round(words/200, 1),
            assessment="good" if 15 <= avg <= 25 else "needs adjustment"))

class SEOAnalyserInput(BaseModel):
    text: str = Field(description="Article to analyse")
    primary_keyword: str = Field(description="Primary target keyword or phrase")

class SEOAnalyserTool(BaseTool):
    name: str = "SEO Keyword Analyser"
    description: str = "Analyse keyword density, headings, and heuristic SEO score."
    args_schema: Type[BaseModel] = SEOAnalyserInput

    def _run(self, text: str, primary_keyword: str) -> str:
        words = text.split()
        kw = primary_keyword.strip()
        count = len(re.findall(r'(?<!\w)' + re.escape(kw) + r'(?!\w)', text, re.I)) if kw else 0
        density = round(count / max(len(words), 1) * 100, 2)
        h1, h2, h3 = (len(re.findall(r'^' + '#' * i + r'\s', text, re.M)) for i in (1,2,3))
        has_lists = bool(re.search(r'^(?:[-*]|\d+\.)\s', text, re.M))
        has_intro = len([p for p in text.split('\n\n') if p.strip()]) >= 2
        score = (25 if 0.5 <= density <= 3 else 0) + (20 if h1 == 1 else 0) + (20 if h2 >= 2 else 10 if h2 else 0) + (15 if has_intro else 0) + (10 if has_lists else 0) + (10 if len(words) >= 500 else 5)
        return json.dumps(dict(primary_keyword=kw, occurrences=count, keyword_density_pct=density,
            h1_count=h1,h2_count=h2,h3_count=h3,has_lists=has_lists,word_count=len(words),
            seo_score_out_of_100=score, recommendation="heuristic checks passed" if score >= 70 else "needs improvement"))

class ResearchSummaryInput(BaseModel):
    topic: str = Field(description="Topic to research")
    audience: str = Field(description="Target audience")

class ResearchSummaryTool(BaseTool):
    name: str = "Research Topic Summariser"
    description: str = "Generate planning questions; mock research tool, no live search or verified facts."
    args_schema: Type[BaseModel] = ResearchSummaryInput

    def _run(self, topic: str, audience: str) -> str:
        return json.dumps({"topic":topic,"audience":audience,"mode":"mock_planning_only",
            "research_questions":[f"What is {topic}?", "What practical examples and limitations matter?", "Which claims require independent verification?"],
            "recommended_angle":f"Practical explanation for {audience}",
            "statistics":[],"notice":"No external sources consulted. Do not invent statistics or citations."})
