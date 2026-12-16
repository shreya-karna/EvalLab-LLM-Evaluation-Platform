"""Optional FastAPI interface. Install with: pip install -e '.[api]'."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from evallab.models import EvaluationCase
from evallab.runner import evaluate

class CaseInput(BaseModel):
    id: str
    prompt: str
    reference: str = ""
    context: str = ""

class EvaluationRequest(BaseModel):
    model_name: str = "echo-demo"
    cases: list[CaseInput] = Field(default_factory=list, max_length=500)

def create_app() -> FastAPI:
    app=FastAPI(title="EvalLab API",version="0.1.0")
    @app.get("/health")
    def health():
        return {"status":"ok"}
    @app.post("/evaluate")
    def run_evaluation(request: EvaluationRequest):
        try:
            cases=[EvaluationCase(**(item.model_dump() if hasattr(item, "model_dump") else item.dict())) for item in request.cases]
            return evaluate(cases,lambda prompt:prompt,model_name=request.model_name).to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=422,detail=str(exc)) from exc
    return app

app=create_app()
