"""Pinned public benchmark loaders for zero-shot ranking tests."""
import csv
import hashlib
import io
import json
import zipfile

from benchmark import SOURCE, dataset, download

ARGUANA_MD5 = "8ad3e3c2a5867cdced806d6503f29b99"


def load(cache,name):
    if name!="arguana":
        ids,docs,queries,_,test,_=dataset(cache,name)
        return ids,docs,queries,test
    archive=cache/"arguana.zip"
    download(SOURCE+"arguana.zip",archive)
    assert hashlib.md5(archive.read_bytes()).hexdigest()==ARGUANA_MD5
    with zipfile.ZipFile(archive) as z:
        def rows(part):
            return [json.loads(x) for x in z.read(f"arguana/{part}.jsonl").splitlines()]
        corpus=sorted(rows("corpus"),key=lambda x:x["_id"])
        ids=[x["_id"] for x in corpus]
        assert len(ids)==8674 and len(set(ids))==len(ids)
        docs=[(x.get("title","")+" "+x["text"]).strip() for x in corpus]
        queries={x["_id"]:x["text"] for x in rows("queries")}
        test={}
        for q,d,y in csv.reader(io.StringIO(z.read("arguana/qrels/test.tsv").decode()),delimiter="\t"):
            if q=="query-id" or q==d:
                continue
            test.setdefault(q,{})[d]=int(y)
    return ids,docs,queries,test
