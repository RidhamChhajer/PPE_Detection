"""Run the service with a controllable, graceful shutdown."""

import uvicorn

def main():
    from app.server import app

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8876, access_log=False))
    app.state.request_shutdown = lambda: setattr(server, "should_exit", True)
    server.run()


if __name__ == "__main__":
    main()
