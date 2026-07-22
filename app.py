import json
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from google import genai
from google.genai import types

app = FastAPI(title="Math Solver API")

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


class SolveRequest(BaseModel):
    problem_id: str
    problem: str


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/solve")
def solve(req: SolveRequest):
    try:

        prompt = f"""
You are an expert arithmetic reasoning engine.

Solve the following word problem carefully.

IMPORTANT RULES:

1. Ignore distractor numbers.
2. Compute the final answer correctly.
3. The answer MUST be a JSON integer.
4. The reasoning must explain the calculations.
5. The reasoning must be at least 80 characters long.
6. Return ONLY valid JSON.
7. Return EXACTLY these keys:
   - reasoning
   - answer
8. No markdown.
9. No extra keys.

Problem:

{req.problem}
"""

        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
                response_schema={
                    "type": "object",
                    "properties": {
                        "reasoning": {
                            "type": "string"
                        },
                        "answer": {
                            "type": "integer"
                        }
                    },
                    "required": [
                        "reasoning",
                        "answer"
                    ]
                }
            )
        )

        result = json.loads(response.text)

        # Validation
        if set(result.keys()) != {"reasoning", "answer"}:
            raise Exception("Invalid keys")

        if not isinstance(result["reasoning"], str):
            raise Exception("reasoning must be string")

        if len(result["reasoning"]) < 80:
            raise Exception("reasoning too short")

        if not isinstance(result["answer"], int):
            raise Exception("answer must be integer")

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
