from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from router import LLMRouter
from database import QueryDatabase

app = FastAPI(title="LLM Router")
templates = Jinja2Templates(directory="templates")

# Initialize router and database
router = LLMRouter()
db = QueryDatabase()

class Query(BaseModel):
    question: str

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Render the dashboard"""
    stats = db.get_stats()
    return templates.TemplateResponse("dashboard.html", {
        "request": request,
        "stats": stats
    })

@app.post("/query")
async def process_query(query: Query):
    """Process a query and return response"""
    # Route the query
    result = router.route_query(query.question)
    
    # Save to database
    db.add_query(
        query=result["query"],
        model=result["model"],
        cost=result["cost"],
        tokens=result["tokens"]
    )
    
    return result

@app.get("/stats")
async def get_stats():
    """Get current statistics"""
    return db.get_stats()