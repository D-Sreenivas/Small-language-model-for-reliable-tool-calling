"""FastAPI Application Main Entrypoint."""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.api.routes import router
from backend.config import settings
from utils.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Modern lifespan handler replacing deprecated on_event handlers."""
    logger.info(f"SLM Tool Calling Backend starting in {settings.APP_ENV} mode...")
    logger.info(f"Host: {settings.HOST}:{settings.PORT}")
    yield
    logger.info("SLM Tool Calling Backend shutting down cleanly.")


app = FastAPI(
    title="Small Language Model for Reliable Tool Calling API",
    version="1.0.0",
    description="Production-grade API serving 1-3B SLM with schema-constrained tool calling.",
    lifespan=lifespan
)

# CORS Middleware for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host=settings.HOST, port=settings.PORT, reload=True)
