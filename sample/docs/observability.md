# Observability

## Prometheus metrics
Metrics are exposed in Prometheus format on port 9102 at the path /metrics. Set metrics_enabled to false to turn the endpoint off.

## Key metrics
records_in_total counts records read from the source. records_failed_total counts records that ended in the dead-letter queue. lag_seconds is the age of the oldest unprocessed record and is the best single signal of a pipeline falling behind.

## Structured logs
Set log_format to json to emit one JSON object per line, which log systems can parse without custom rules. The default format is plain text.

## Tracing
Quillstream can export OpenTelemetry traces. Set the QUILL_OTLP_ENDPOINT environment variable to your collector address and every batch becomes a trace with spans for the source, each transform and the sink.

## Suggested alerts
Alert when lag_seconds stays above 300 for ten minutes, and when records_failed_total grows faster than 1 percent of records_in_total over an hour.
