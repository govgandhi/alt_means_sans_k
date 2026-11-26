"""The archived Gensim recipe, with one worker and the project's BLAS/table fixes."""

import numpy as np
from gensim.models import Word2Vec

from data import digest, walks
from readout import compare, representations, starts
from gensim_training import require_correct_blas, set_negative_table, train_checked


def benchmark(adj, y, cell, seed, anchors):
    require_correct_blas()
    traced = walks(adj,cell.rng(seed,81),10,80)
    corpus = traced.tolist()
    degree = np.diff(adj.indptr)
    models, initial_hashes = [], []
    for epochs in (4,1):
        model = Word2Vec(vector_size=64,window=10,negative=5,min_count=0,sg=1,
                         workers=1,sample=.001,ns_exponent=.75,epochs=epochs,
                         seed=7000+seed,alpha=.025/epochs,min_alpha=.0001/epochs)
        model.build_vocab(corpus)
        set_negative_table(model)
        ix = np.argsort(np.asarray(model.wv.index_to_key))
        initial_hashes.append(digest(model.wv.vectors[ix],model.cum_table))
        train_checked(model,corpus)
        models.append(np.array([model.wv.vectors[ix],model.syn1neg[ix]],dtype=float))
    assert initial_hashes[0] == initial_hashes[1]
    left, right = map(representations,models)
    output = {"initial_hash":initial_hashes[0], "walk_hash":digest(traced), "geometry":{}}
    for name in left:
        for centered in (False,True):
            key = name + ("_centered" if centered else "")
            output["geometry"][key] = compare(left[name],right[name],y,degree,anchors,centered)
    if cell.degree==5 and cell.signal==1.25 and not cell.hubs:
        output["native50"] = compare(left["native"],right["native"],y,degree,starts(len(y),seed+650,50))
    return output, models
