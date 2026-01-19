from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import requests
import json

# ==================================================
# PUT YOUR NEW GEMINI API KEY HERE
# ==================================================
GEMINI_API_KEY = "AIzaSyARu9x27Okrt2KIIxdCYqXr1MJ4ZqwckdQ"

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
)

# -------------------- APP SETUP --------------------

app = FastAPI(title="AI Learning Path Generator")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------- DATA MODELS --------------------

class RoadmapRequest(BaseModel):
    subject: str
    level: str
    goal: str | None = ""
    time_per_day: str


class Phase(BaseModel):
    phase_name: str
    topics: list[str]
    estimated_days: int


class RoadmapResponse(BaseModel):
    title: str
    total_duration_days: int
    phases: list[Phase]

# -------------------- PROMPT --------------------

SYSTEM_PROMPT = """
You are an AI Learning Path Generator.

STRICT RULES:
- DO NOT explain anything
- DO NOT define concepts
- DO NOT give examples
- DO NOT give tips or resources
- DO NOT include links
- ONLY generate a structured learning roadmap
- Output MUST be valid JSON
- Topic names must be short noun phrases only
"""

def build_prompt(data: RoadmapRequest) -> str:
    return f"""
{SYSTEM_PROMPT}

Create a learning roadmap for:

Subject: {data.subject}
Level: {data.level}
Goal: {data.goal}
Time per day: {data.time_per_day}

Return ONLY JSON in this format:

{{
  "title": "string",
  "total_duration_days": number,
  "phases": [
    {{
      "phase_name": "string",
      "topics": ["topic 1", "topic 2"],
      "estimated_days": number
    }}
  ]
}}
"""

# -------------------- ENDPOINT --------------------

@app.post("/generate-roadmap", response_model=RoadmapResponse)
def generate_roadmap(data: RoadmapRequest):
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": build_prompt(data)}
                ]
            }
        ]
    }

    response = requests.post(
        GEMINI_URL,
        headers={"Content-Type": "application/json"},
        json=payload,
        timeout=30
    )

    if response.status_code != 200:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini API error: {response.text}"
        )

    try:
        text = response.json()["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        raise HTTPException(
            status_code=500,
            detail="Invalid response structure from Gemini"
        )

    # Remove markdown if Gemini adds it
    text = text.replace("```json", "").replace("```", "").strip()

    try:
        roadmap = json.loads(text)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Gemini did not return valid JSON"
        )

    return RoadmapResponse(**roadmap)
