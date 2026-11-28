"""HTTP API сервісу результатів."""
from fastapi import FastAPI

from .scores import Board, best_score

app = FastAPI()
board = Board([])

@app.get("/scores/best")
def get_best(limit: int = 10):
    """Return the best score among the last results."""
    return {"best": best_score(board.items[-limit:])}

@app.post("/board/items", summary="Add a result", description="Adds one result to the board.")
def add_item(value: int):
    board.add(value)
    return {"count": len(board.items)}

@app.get("/board/total", operation_id="board_total")
def total_endpoint():
    return {"total": board.total()}

@app.route("/health", methods=["GET"])
def health():
    return {"status": "ok"}