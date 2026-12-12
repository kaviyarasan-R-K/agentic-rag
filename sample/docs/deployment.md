# Deployment

## Docker image
Official images are published for each release. Mount your pipeline code at /app and set the command to `quill run /app/pipeline.py`. Pass secrets as environment variables, not as files baked into the image.

## Running on Kubernetes
Run each pipeline as a Deployment with one replica per partition group. Attach a PersistentVolumeClaim for the checkpoint directory so progress survives pod restarts. Without a persistent volume a restarted pod reprocesses data from the beginning.

## Health checks
Quillstream serves a health endpoint at /healthz on port 8081. It returns 200 when workers are alive and the sink is reachable. Use it for both liveness and readiness probes.

## Graceful shutdown
On SIGTERM the pipeline stops reading, finishes the batches in flight and saves a checkpoint. The time allowed for this is shutdown_grace, which defaults to 30 seconds. Set the Kubernetes terminationGracePeriodSeconds higher than shutdown_grace.

## Scaling workers
Increase worker_count to use more CPU cores in one process. To scale beyond one machine, run more replicas and give each its own partition group.
