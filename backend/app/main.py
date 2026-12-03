import asyncio
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import memory, models, reviews, tasks, traces
from app.api.validation import install_validation_error_handler
from db.models import Base, engine

# Setup logging config
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Multi-Agent Orchestrator API",
    description="Decomposes, executes, and validates natural language tasks using specialized agents.",
    version="1.0.0"
)

install_validation_error_handler(app)

# CORS middleware config
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Mount Routers
app.include_router(tasks.router)
app.include_router(memory.router)
app.include_router(models.router)
app.include_router(reviews.router)
app.include_router(traces.router)

@app.on_event("startup")
async def startup_event():
    logger.info("Initializing operational database tables...")
    try:
        async with engine.begin() as conn:
            # Create all tables in public operational schema
            await conn.run_sync(Base.metadata.create_all)
            logger.info("Successfully created database tables on startup.")
    except Exception as e:
        logger.error(f"Error creating database tables on startup: {str(e)}")

    # Load the predictive risk model artifact, or train one on first boot.
    # Run in a worker thread so model fitting does not block startup.
    try:
        from app.tools.predictive_ml import initialize_model

        model_health = await asyncio.to_thread(initialize_model)
        logger.info(
            "Predictive risk model ready: v%s (accuracy=%.4f, f1=%.4f)",
            model_health["model_version"],
            model_health["accuracy"],
            model_health["f1_score"],
        )
    except Exception as e:
        logger.error(f"Error initializing predictive risk model: {str(e)}")

@app.get("/")
def health_check():
    return {"status": "healthy", "service": "agent-orchestration-backend"}
