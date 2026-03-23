from pymilvus import MilvusClient
from sentence_transformers import SentenceTransformer

st = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)


uri = "http://dev-milvus.app.fintech.com"
token = "graghu:6lND0PskP09G"
db_name = "default"
client = MilvusClient(uri=uri, token=token, db_name=db_name)


query = "NRE plans available subscription billing"

query_embedding = st.encode(query, convert_to_numpy=True).tolist()

result = client.search(
    collection_name="azure_tickets",
    output_fields=["document"],
    data=[query_embedding],
    limit=5,
)

print(result)
