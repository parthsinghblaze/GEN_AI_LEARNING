from fastapi import FastAPI, Query
from embedding.embedding import store_pdf_controller
from redis_config.redis_rq import queues
app = FastAPI()

@app.get("/")
def root():
    return { "status": "Server is up and running" }


# will try to use worker queue for this to creating the chunking
@app.post("/store-pdf")
def store_pdf():
    job = queues.enqueue(store_pdf_controller)
    return {
        "jobId": job.id
    }

@app.get("/get-store-pdf-status")
def get_store_pdf_status(job_id):
    job = queues.fetch_job(job_id=job_id)

    result = job.return_value()
    return { "data": result }