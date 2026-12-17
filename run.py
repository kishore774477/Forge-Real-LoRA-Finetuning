import os

import uvicorn

from forge.server import create_app

app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("FORGE_PORT", "8470"))
    uvicorn.run(app, host="127.0.0.1", port=port)
