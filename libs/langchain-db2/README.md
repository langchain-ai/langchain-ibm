# langchain-db2

This package contains the LangChain integration with the connector to Db2 vector store. This will allow user to leverage the vector store and vector search ability of the IBM Db2 relational database.

## Installation

```bash
pip install -U langchain-db2
```

See more details of how to use it in the Jupyter Notebook: langchain-db2/docs/db2.ipynb (This link will be updated https://github.com/langchain-ai/langchain-ibm/blob/756f43fe392f70f6c4b755d7966ea8ee1cc42759/libs/langchain-db2/docs/db2.ipynb)

## Vector indexes

With Db2 12.1.5 or later you can build a DiskANN vector index and search it:

```python
from langchain_db2 import DB2VS, Db2DistanceStrategy, drop_index

vector_store = DB2VS(
    embedding_function=embeddings,
    table_name="DOCS",
    client=connection,
    distance_strategy=Db2DistanceStrategy.COSINE,
    tablespace="TS32K",  # large pages, see below
    approximate_search=True,  # lets searches use the index
)
vector_store.add_texts(texts)
vector_store.create_index("DOCS_VIDX", if_exists="replace")
results = vector_store.similarity_search("query", k=4)

drop_index(connection, "DOCS_VIDX")
```

- Only `EUCLIDEAN_DISTANCE`, `EUCLIDEAN_SQUARED` and `COSINE` can be indexed.
- `approximate_search=True` runs searches with `FETCH APPROX FIRST`. The optimizer still
  decides by cost, so small tables may be scanned.
- The page size of the table's tablespace limits the dimension that can be indexed:
  roughly below 256 on 4K pages, 512 on 8K, 1024 on 16K and 2048 on 32K. `tablespace`
  applies only when the store creates the table.
- On Db2 12.1.5.0 creating a vector index requires DBADM authority (known issue
  DT498216, fixed in Db2 update 94858).
