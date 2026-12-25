import uvicorn
from fastapi import FastAPI
from backend import rps_router

app = FastAPI(title="Rock Paper Scissors API")
app.include_router(rps_router)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)