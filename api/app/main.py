"""The API of the daily report, and for local use the frontend at /. Run from the root: uv run fastapi dev api/app/main.py"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import settings
from .routers import articles, reports, system

class RevalidatedStaticFiles(StaticFiles):
    """Static files that the browser checks with the server on every load (a cheap 304 when nothing changed), so an edit of the frontend shows at once."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app = FastAPI(title="ESGnews Daily Report API", version="1.0.0", docs_url="/docs", openapi_url="/openapi.json")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET"], allow_headers=["*"])

for module in (system, reports, articles):
    app.include_router(module.router, prefix="/api/v1")

if settings.frontend_dir.is_dir():  # for local use, one process serves both; the frontend still reaches the API only over HTTP. Mounted last, so /api/v1 and /docs come first
    app.mount("/", RevalidatedStaticFiles(directory=settings.frontend_dir, html=True), name="frontend")
