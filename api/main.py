import json
import os
import torch
import logging
logging.basicConfig(level = logging.INFO, format = '%(asctime)s %(levelname)s %(name)s: %(message)s')
logger = logging.getLogger(__name__)

from fastapi import FastAPI
from contextlib import asynccontextmanager

from api.config import saved_corpus_path, saved_manager_path
from api.state import RAGState
from api.routers import ask_hybrid_search,bc_search,index_size,ingest,bm25_search,get_doc_by_id, live_doc_delete

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info('Server starting')
    app.state.rag_state = RAGState()
    yield
    rag_state = app.state.rag_state
    with rag_state.state_lock:
        if rag_state.index_changed == True:
            logger.info('Saving new index')
            os.makedirs(os.path.dirname(saved_manager_path), exist_ok = True)

            torch.save(rag_state.bitconsensus_index, saved_manager_path)

            os.makedirs(os.path.dirname(saved_corpus_path), exist_ok = True)
            with open(saved_corpus_path, mode = 'w') as c:
                for doc in rag_state.doc_list:
                    c.write(json.dumps(doc) + '\n')

    logger.info('Server stopped')

app = FastAPI(lifespan = lifespan)
app.include_router(ask_hybrid_search.router)
app.include_router(bc_search.router)
app.include_router(index_size.router)
app.include_router(ingest.router)
app.include_router(bm25_search.router)
app.include_router(get_doc_by_id.router)
app.include_router(live_doc_delete.router)
