import json
import torch

from fastapi import FastAPI
from contextlib import asynccontextmanager

from api.config import saved_corpus_path, saved_manager_path
from api import state
from api.routers import ask_hybrid_search,bc_search,index_size,ingest,bm25_search,get_doc_by_id, live_doc_delete
@asynccontextmanager
async def lifespan(app: FastAPI):
    print('Starting')
    yield
    with state.state_lock:
        if state.index_changed == True:
            print('saving new corpus')
            torch.save(state.bitconsensus_index, saved_manager_path)

            with open(saved_corpus_path, mode = 'w') as c:
                for doc_dict in state.doc_list:
                    c.write(json.dumps(doc_dict) + '\n')

    print('stopping')

app = FastAPI(lifespan = lifespan)
app.include_router(ask_hybrid_search.router)
app.include_router(bc_search.router)
app.include_router(index_size.router)
app.include_router(ingest.router)
app.include_router(bm25_search.router)
app.include_router(get_doc_by_id.router)
app.include_router(live_doc_delete.router)
