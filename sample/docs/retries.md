# Retries and Backoff

## How retries work
When a sink write fails with a temporary error, Quillstream retries the failed batch automatically. The number of attempts is controlled by max_retries, which defaults to 5. After the final attempt fails, the batch is sent to the dead-letter queue.

## Exponential backoff
The delay between attempts grows exponentially. The first delay is backoff_base seconds, which defaults to 0.5, and each later delay is multiplied by backoff_factor, which defaults to 2. With the defaults the delays are 0.5, 1, 2, 4 and 8 seconds.

## Jitter
To stop many workers retrying at the same moment, Quillstream adds random jitter of up to 20 percent to each delay. You can turn jitter off by setting jitter to false, which is useful only in tests.

## Which errors are retried
Timeouts, connection resets and HTTP 503 responses are retryable. Validation errors and schema mismatches are never retried because repeating the call cannot fix them. Those records go straight to the dead-letter queue.

## The dead-letter queue
Failed batches are written as JSON lines to the file set by dlq_path, which defaults to .quill/dlq.jsonl. Run `quill replay-dlq` to feed them back through the pipeline after you have fixed the cause.
