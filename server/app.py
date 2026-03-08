"""FastAPI application for the ARC Collective Environment."""

from arc_collab_env.models import ArcCollabAction, ArcCollabObservation
from arc_collab_env.server.arc_collab_environment import ArcCollabEnvironment
from openenv.core.env_server import create_app

app = create_app(
    ArcCollabEnvironment,
    ArcCollabAction,
    ArcCollabObservation,
    env_name="arc_collab_env",
)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


def main():
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
