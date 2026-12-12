# Errors and Troubleshooting

## Common exceptions
ValidationError is raised when a record does not match the declared schema. SinkTimeout means the destination did not answer within sink_timeout seconds, which defaults to 30. SchemaMismatch is raised when the sink table has columns that the pipeline does not produce.

## Reading the logs
By default logs are printed to standard error. Set log_file to write them to a file instead. Each line includes the pipeline name, the worker id and a batch number so you can follow one batch across workers.

## Using quill doctor
Run `quill doctor` when something looks wrong. It checks the configuration file, the checkpoint directory permissions and connectivity to the source and sink, and it prints a suggestion for every failed check.

## Memory keeps growing
If memory use grows steadily, the batch size is usually too large for your record size. Lower batch_size, or lower worker_count, and watch the records_in_total metric to confirm that throughput stays acceptable.

## The pipeline seems stuck
First check the lag_seconds metric. If lag grows while records_in_total is flat, look at the checkpoint directory: a read-only volume prevents progress from being saved and makes the pipeline wait. Fix the permissions and restart.
