# Ask questions about a document collection with a hybrid RAG pipeline:
# BitConsensus (binary vector index) + BM25, fused with reciprocal rank fusion,
# then answered by a local Ollama model using only the retrieved documents.
#
# Run from the repository root:  python -m RAG.pipeline.ask_hybrid_search
# Type a question at the prompt, or "bye" to quit.
#
# ---------------------------------------------------------------------------
# USING YOUR OWN CORPUS: change the lines marked "CHANGE FOR YOUR CORPUS" below.
#   1. document_path   -> path to your corpus file
#   2. manager_path    -> a new file name for your corpus's index
#   3. doc_text        -> the field names your documents use
#
# OPTIONAL SETTINGS (marked "OPTIONAL" below)
#   - model             -> any model available in Ollama
#   - model_instruction -> any instruction you want the model to follow
#   - encoder           -> any sentence-transformers model
#
# The corpus must be a JSON Lines file: one JSON object per line, for example
#   {"title": "...", "description": "..."}
#
# LIMITATIONS
#   - The augmented generation was tested only on AG News: short news articles.
#     It has NOT been tested on longer documents such as full articles, papers
#     or reports, and this pipeline does no chunking, so retrieval and answer
#     quality on long documents are unknown.
#   - The default encoder (all-MiniLM-L6-v2) is an English model. You can swap
#     it for another one (see the encoder line below), but a new encoder needs
#     its own projection matrix file and a rebuilt index.
#   - The default LLM is a small local model (gemma3, 4B), so answers can still
#     be wrong; check them against the printed sources. A larger model may
#     answer better but needs more memory.
#   - Tested with corpora of up to 100,000 documents. Larger corpora should work, 
#     because the index grows its buffers automatically, but memory use,
#     index build time and BM25 search speed grow with corpus size and 
#     haven't been measured beyond that.
# ---------------------------------------------------------------------------

import json

from src.encoder import HVEncoder
from RAG.bitconsensus.bc_function import build_bitconsensus
from RAG.bm25.build_bm25 import build_bm25
from RAG.hybrid_search.hybrid_search_func import hybrid_search
from RAG.prompt_augmentation.query_prep import augmented_generation_pipeline

# OPTIONAL: to use another sentence-transformers model, pass it in, for example
#   HVEncoder(model = 'BAAI/bge-small-en-v1.5',
#             matrix_path = 'projection_matrix/bge_small_matrix.pt')
# The input dimension is read from the model automatically, but the saved
# projection matrix only fits the encoder it was created for, so give a new
# encoder a new matrix_path. Indexes built with the old encoder must be rebuilt
# (use a new manager_path or delete the old index file).
encoder = HVEncoder()

# CHANGE FOR YOUR CORPUS: give every corpus its own index file name.
# If this file exists it is loaded; otherwise the index is built from the corpus
# (slow, once) and saved here. Reusing another corpus's file name silently loads
# the wrong index, and the answers will cite the wrong documents.
# The folder (RAG/bitconsensus/manager/) must exist before the first build.
manager_path = 'RAG/bitconsensus/manager/AG_news_manager'

# CHANGE FOR YOUR CORPUS: path to your JSON Lines corpus file.
# The default AG News corpus is not in the repository; fetch it first with
# dataset/AG_news/ag_news_fetch.py.
document_path ='dataset/AG_news/corpus.jsonl'

n_candidate = 20
final_top_n = 3

# OPTIONAL: any model available in Ollama works, for example 'llama3.2' or
# 'qwen2.5'. Download it first with:  ollama pull <model name>
model = 'gemma3'

# OPTIONAL: set this to whatever instruction you want the model to follow.
model_instruction = 'You are answering questions using news articles. Read the context below carefully. If the context fully or partly answers the question, answer in one or two complete sentences in your own words, using only facts stated in the context. The answer may be worded differently from the question, so look for the meaning, not the exact words. Do not copy headlines. Only if none of the context is related to the question, reply exactly with: the provided context does not contain the answer'
temperature = 0

#---prep dataset---
doc_list = []
with open(document_path, mode = 'r')as ds:
    for line in ds:
        doc = json.loads(line)
        # CHANGE FOR YOUR CORPUS: use your own field names. AG News uses
        # 'title' and 'description'; BEIR datasets (e.g. SciFact) use 'title'
        # and 'text'. A field name your file does not have raises a KeyError.
        doc_text = (doc['title'] + '\n' + doc['description'])
        doc_list.append(doc_text)

#---index construction---
# The first run on a new corpus encodes every document and builds the index,
# which can take several minutes; later runs load the saved file.
# If you edit or replace your corpus file, delete its index file so it is rebuilt.
print('Constructing BitConsensus index')
bitconsensus_index = build_bitconsensus(encoder, doc_list, 0.2, manager_path)

print('Constructing bm25 index')
bm25_index = build_bm25(doc_list)

#---Ask away---
while True:
    question = input('Ask me a question: ')
    question = [question]
    if question[0].strip().lower() == 'bye':
        print('Bye')
        break
    if question[0].strip() == '':
        print('Please ask me a question')
        continue

#---retrieval---
    consolidated_retrieved_doc_id_list = hybrid_search(bitconsensus_index, encoder, bm25_index, question, n_candidate, final_top_n)

#---augmentation and generation---
    cached_response, source_doc_id_whole = augmented_generation_pipeline(consolidated_retrieved_doc_id_list, doc_list, question, model, model_instruction, temperature)

#---print response---
    print(cached_response[0])
    print('Sources:')
    for rank, doc_id in enumerate(source_doc_id_whole[0], start = 1):
        preview_text = doc_list[doc_id].replace('\n', ' ')[:100]
        print(f'[{rank}] doc {doc_id}: {preview_text}...')